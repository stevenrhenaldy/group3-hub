"""JSON API for the g3 CLI and other automation: /api/v1/*.

Every route except the two login routes depends on `deps.api_member` (Bearer token) and
returns JSON. Use pydantic models for request/response bodies (they document /api/docs).
Blocking work (Kaggle, R2, git, numpy) runs in the threadpool, i.e. define those routes with
plain `def`; the async login routes wait on GitHub and hand their database write to the pool.

Routes (behaviour per docs/ARCHITECTURE.md):

POST /api/v1/auth/device              (no token) start a GitHub device login for `g3 auth`
       -> DeviceStartOut {device_code, user_code, verification_uri, expires_in, interval}
       503 when GitHub login is not configured; 400 when GitHub refuses (str(OAuthError))
POST /api/v1/auth/device/token        (no token) body {device_code, label}: poll it
       -> {"status": "pending" | "slow_down"} until the member approves on GitHub, then
          {"status": "ok", "member", "token"}: a new hub token labelled "g3 auth on <label>"
       400 expired / denied / failed (str(OAuthError)); 403 GitHub account not in team.yaml
GET  /api/v1/me                       -> {"member": str, "is_admin": bool}
GET  /api/v1/quota                    -> QuotaOut: the fields of status.quota_status(conn, team,
                                          member, now) (dataclass -> pydantic model)
GET  /api/v1/experiments              -> list[ExperimentOut]: status.experiment_summaries(conn, snapshot)
GET  /api/v1/submissions?limit=50     -> list[SubmissionOut] (limit 1..500)
       SubmissionOut: {kaggle_ref, submitted_at, member, exp_id, description, file_name,
                       status, public_score, linked_by, agreement}
POST /api/v1/weights/presign          body PresignIn {exp_id, filename, sha256, bytes}
       400: exp_id not matching g3.bundle.EXP_ID_RE, bad filename/sha256/bytes (storage regexes,
            0 < bytes <= storage.MAX_BYTES)
       403: exp_id owner != caller
       -> {"exists": true,  "key", "entry": {name, sha256, bytes, key}}  when storage.head(key)
                                                                         == bytes (also record it)
          {"exists": false, "key", "url", "headers": {...}, "entry": {...}} otherwise
POST /api/v1/weights/complete         body {key}
       400 unless key == storage.object_key(exp_id, sha256, filename) for parts that pass the
           same checks as presign (split the key on "/": weights, owner, exp_id, sha256, filename)
       403 if owner != caller; 404 if storage.head(key) is None (not uploaded)
       bytes = storage.head(key) (R2 already verified the content against the signed sha256)
       -> entry {name, sha256, bytes, key}; db.record_weight(...)
GET  /api/v1/experiments/{exp_id}/weights
       404 unknown (not in merged snapshot); 409 if a needed weights.json is missing
       -> {"exp_id", "files": [{"exp_id" (model id), name, sha256, bytes, key,
                                "url": storage.presign_get(key)}]}
          (for an ensemble: the files of every component model)
POST /api/v1/submissions              body SubmitIn {exp_id, message (1..200 chars),
                                                     test_sha256, dry_run: bool = False,
                                                     force: bool = False}
       The quota check `g3 submit` runs before it submits with the member's own Kaggle CLI.
       The hub never submits: dry_run false -> 410 telling the caller to update g3.
       force: go past the caller's daily share before the open time (never the team limit);
       a forced submission's description reads "[member][exp_id] (forced) message".
       Steps 1-5 of docs/ARCHITECTURE.md "Submission rules". Use
       request.app.state.submit_lock (threading.Lock) around step 4. Kaggle failures -> 503
       with the error text.
       -> SubmitOut {submitted: false, description: str (what to submit with),
                     decision: QuotaOut, predicted_counts: list[int] (bincount, length 5),
                     already_submitted: list[PriorOut] (status.same_predictions: files on
                     Kaggle with the same predictions; g3 refuses to submit those again)}
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from g3.bundle import EXP_ID_RE
from g3.data import N_CLASSES
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from hub import auth, db, kaggle_sync, status, storage
from hub.config import Settings
from hub.deps import (
    api_member,
    get_conn,
    get_kaggle,
    get_registry,
    get_settings,
    get_storage,
)
from hub.kaggle_sync import KaggleClient
from hub.registry import Registry
from hub.storage import Storage

router = APIRouter(prefix="/api/v1", tags=["api"])

Member = Annotated[str, Depends(api_member)]
AUTH = [Depends(api_member)]  # route-level: every /api/v1 route needs a valid token
Conn = Annotated[sqlite3.Connection, Depends(get_conn)]
RegistryDep = Annotated[Registry, Depends(get_registry)]
StorageDep = Annotated[Storage, Depends(get_storage)]
KaggleDep = Annotated[KaggleClient, Depends(get_kaggle)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


# --------------------------------------------------------------------------- models


class DeviceStartOut(BaseModel):
    device_code: str
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int


class DeviceTokenIn(BaseModel):
    device_code: str = Field(min_length=1, max_length=200)
    label: str = Field("", max_length=80)  # e.g. the machine's host name


class DeviceTokenOut(BaseModel):
    status: Literal["pending", "slow_down", "ok"]
    member: str | None = None
    token: str | None = None  # the new hub token, only with status "ok"


class MeOut(BaseModel):
    member: str
    is_admin: bool


class QuotaOut(BaseModel):
    member: str
    allowed: bool
    reason: str
    team_used: int
    team_daily: int
    extras_used: int
    extra_pool: int
    per_member: dict[str, int]
    unattributed: int
    opens_at: datetime
    resets_at: datetime
    synced_at: str | None
    forced: bool = False


class ExperimentOut(BaseModel):
    id: str
    owner: str
    kind: str
    title: str
    cv_macro_f1: float | None
    public_best: float | None
    params: int
    verdict: str
    tags: list[str]
    conclusion: str
    has_weights: bool


class SubmissionOut(BaseModel):
    kaggle_ref: int
    submitted_at: datetime
    member: str | None
    exp_id: str | None
    description: str
    file_name: str
    status: str
    public_score: float | None
    linked_by: str | None  # how the experiment was found: prefix / ledger / content
    agreement: float | None  # content links: share of test labels equal to the bundle's


class PresignIn(BaseModel):
    exp_id: str
    filename: str
    sha256: str
    bytes: int


class WeightEntry(BaseModel):
    name: str
    sha256: str
    bytes: int
    key: str


class PresignOut(BaseModel):
    exists: bool
    key: str
    entry: WeightEntry
    url: str | None = None  # only when the upload is still needed
    headers: dict[str, str] | None = None


class CompleteIn(BaseModel):
    key: str


class WeightFileOut(WeightEntry):
    exp_id: str  # the model whose weights these are (an ensemble lists its components' files)
    url: str


class WeightsOut(BaseModel):
    exp_id: str
    files: list[WeightFileOut]


class SubmitIn(BaseModel):
    exp_id: str
    message: str = Field(min_length=1, max_length=200)
    test_sha256: str
    dry_run: bool = False  # must be true: the hub only checks, members submit themselves
    force: bool = False  # take a slot beyond the daily share before the open time


class PriorOut(BaseModel):
    kaggle_ref: int
    submitted_at: datetime
    member: str | None
    exp_id: str | None
    public_score: float | None
    status: str
    agreement: float


class SubmitOut(BaseModel):
    submitted: bool  # always false: the member's g3 submits with their own Kaggle account
    description: str  # the Kaggle description to submit with
    decision: QuotaOut
    predicted_counts: list[int]  # how many test images are predicted as each class
    already_submitted: list[PriorOut]  # files on Kaggle with the same predictions


# --------------------------------------------------------------------------- helpers


@contextmanager
def _kaggle_errors() -> Iterator[None]:
    """Turn any failure of the Kaggle client into a 503 for the caller."""
    try:
        yield
    except Exception as exc:
        raise HTTPException(503, detail=f"Kaggle error: {exc}") from exc


def _check_upload_fields(exp_id: str, sha256: str, filename: str) -> None:
    if not EXP_ID_RE.fullmatch(exp_id):
        raise HTTPException(400, detail="exp_id must look like <owner>-<NNN>-<slug>, e.g. alice-003-specaug.")
    if not storage.FILENAME_RE.fullmatch(filename):
        raise HTTPException(400, detail="filename must be 1-128 letters, digits, '.', '_' or '-'.")
    if not storage.SHA256_RE.fullmatch(sha256):
        raise HTTPException(400, detail="sha256 must be 64 lowercase hex characters.")


def _check_owner(exp_id: str, member: str) -> None:
    if exp_id.split("-", 1)[0] != member:
        raise HTTPException(403, detail="Only the experiment's owner can upload its weights.")


def _record_upload(conn: sqlite3.Connection, member: str, exp_id: str, sha256: str, filename: str, size: int) -> WeightEntry:
    key = storage.object_key(exp_id, sha256, filename)
    db.record_weight(
        conn,
        db.WeightRow(
            key=key,
            exp_id=exp_id,
            member=member,
            name=filename,
            sha256=sha256,
            bytes=size,
            uploaded_at=db.utcnow(),
        ),
    )
    return WeightEntry(name=filename, sha256=sha256, bytes=size, key=key)


def _model_ids(registry: Registry, exp_id: str) -> list[str]:
    """The model ids whose weights make up an experiment: itself, or an ensemble's components."""
    exp = registry.snapshot.experiments[exp_id]
    if exp.record.kind == "model":
        return [exp_id]
    return [component.id for component in exp.record.components]


def _sync_mirror(conn: sqlite3.Connection, kaggle: KaggleClient, registry: Registry) -> None:
    with _kaggle_errors():
        kaggle_sync.sync_submissions(conn, kaggle, registry.snapshot)


# --------------------------------------------------------------------------- login (g3 auth)


@router.post("/auth/device")
async def device_start(settings: SettingsDep) -> DeviceStartOut:
    """Start a GitHub device login; the CLI shows user_code and polls /auth/device/token."""
    if not settings.github_client_id:
        raise HTTPException(503, detail="GitHub login is not configured on this hub.")
    try:
        start = await auth.github_device_start(settings)
    except auth.OAuthError as exc:
        # Not 502: Cloudflare replaces the body of a 502, so the member would not see why.
        raise HTTPException(400, detail=str(exc)) from exc
    return DeviceStartOut(**asdict(start))


def _token_label(label: str) -> str:
    """"g3 auth on <label>", keeping printable characters only."""
    clean = "".join(ch for ch in label if ch.isprintable()).strip()
    return f"g3 auth on {clean}" if clean else "g3 auth"


@router.post("/auth/device/token")
async def device_token(body: DeviceTokenIn, settings: SettingsDep, registry: RegistryDep, conn: Conn) -> DeviceTokenOut:
    """Poll a device login. Once approved on GitHub by a team member, issue them a hub token."""
    try:
        poll = await auth.github_device_poll(settings, body.device_code)
    except auth.OAuthError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    if poll.state != "ok":
        return DeviceTokenOut(status=poll.state)
    member = registry.snapshot.team.member_by_github(poll.login)
    if member is None:
        raise HTTPException(
            403, detail=f"The GitHub account {poll.login} is not listed in team.yaml. Ask an admin to add you."
        )
    token = await run_in_threadpool(auth.issue_token, conn, member.name, _token_label(body.label))
    return DeviceTokenOut(status="ok", member=member.name, token=token)


# --------------------------------------------------------------------------- read routes


@router.get("/me", dependencies=AUTH)
def me(member: Member, registry: RegistryDep) -> MeOut:
    return MeOut(member=member, is_admin=registry.snapshot.team.is_admin(member))


@router.get("/quota", dependencies=AUTH)
def quota(member: Member, conn: Conn, registry: RegistryDep) -> QuotaOut:
    decision = status.quota_status(conn, registry.snapshot.team, member, db.utcnow())
    return QuotaOut(**asdict(decision))


@router.get("/experiments", dependencies=AUTH)
def experiments(conn: Conn, registry: RegistryDep) -> list[ExperimentOut]:
    rows = status.experiment_summaries(conn, registry.snapshot)
    return [ExperimentOut(**asdict(row)) for row in rows]


@router.get("/submissions", dependencies=AUTH)
def recent_submissions(conn: Conn, limit: int = Query(50, ge=1, le=500)) -> list[SubmissionOut]:
    return [SubmissionOut(**asdict(row)) for row in db.list_submissions(conn, limit=limit)]


# --------------------------------------------------------------------------- weights


@router.post("/weights/presign", dependencies=AUTH)
def presign_upload(body: PresignIn, member: Member, conn: Conn, store: StorageDep) -> PresignOut:
    _check_upload_fields(body.exp_id, body.sha256, body.filename)
    if not 0 < body.bytes <= storage.MAX_BYTES:
        raise HTTPException(400, detail=f"bytes must be between 1 and {storage.MAX_BYTES}.")
    _check_owner(body.exp_id, member)

    key = storage.object_key(body.exp_id, body.sha256, body.filename)
    if store.head(key) == body.bytes:
        # Already uploaded (content-addressed key): nothing to transfer, just record it.
        entry = _record_upload(conn, member, body.exp_id, body.sha256, body.filename, body.bytes)
        return PresignOut(exists=True, key=key, entry=entry)

    url, headers = store.presign_put(key, body.sha256, body.bytes)
    entry = WeightEntry(name=body.filename, sha256=body.sha256, bytes=body.bytes, key=key)
    return PresignOut(exists=False, key=key, entry=entry, url=url, headers=headers)


@router.post("/weights/complete", dependencies=AUTH)
def complete_upload(body: CompleteIn, member: Member, conn: Conn, store: StorageDep) -> WeightEntry:
    parts = body.key.split("/")
    if len(parts) != 5 or parts[0] != "weights":
        raise HTTPException(400, detail="key must look like weights/<owner>/<exp_id>/<sha256>/<filename>.")
    _, _, exp_id, sha256, filename = parts
    _check_upload_fields(exp_id, sha256, filename)
    if storage.object_key(exp_id, sha256, filename) != body.key:
        raise HTTPException(400, detail="key does not match its experiment id, sha256 and filename.")
    _check_owner(exp_id, member)

    size = store.head(body.key)
    if size is None:
        raise HTTPException(404, detail="Nothing uploaded under this key yet. Upload the file first.")
    return _record_upload(conn, member, exp_id, sha256, filename, size)


@router.get("/experiments/{exp_id}/weights", dependencies=AUTH)
def experiment_weights(exp_id: str, registry: RegistryDep, store: StorageDep) -> WeightsOut:
    snapshot = registry.snapshot
    if exp_id not in snapshot.experiments:
        raise HTTPException(404, detail=f"Unknown experiment {exp_id}.")
    files: list[WeightFileOut] = []
    for model_id in _model_ids(registry, exp_id):
        model = snapshot.experiments.get(model_id)
        if model is None or not model.weights:
            raise HTTPException(409, detail=f"{model_id} has no weights.json yet, so its weights are not in R2.")
        for raw in model.weights.get("files", []):
            entry = WeightEntry.model_validate(raw)
            files.append(WeightFileOut(exp_id=model_id, url=store.presign_get(entry.key), **entry.model_dump()))
    return WeightsOut(exp_id=exp_id, files=files)


# --------------------------------------------------------------------------- submissions


@router.post("/submissions", dependencies=AUTH)
def check_submission(
    body: SubmitIn,
    request: Request,
    member: Member,
    conn: Conn,
    registry: RegistryDep,
    kaggle: KaggleDep,
) -> SubmitOut:
    """Check a submission against the bundle rules and today's quota; never submits."""
    if not body.dry_run:
        raise HTTPException(
            410,
            detail="The hub no longer submits to Kaggle. Update g3 (git pull in the registry) and run "
            "g3 submit again: it submits with your own Kaggle account.",
        )
    snapshot = registry.snapshot
    exp = snapshot.experiments.get(body.exp_id)
    if exp is None:
        raise HTTPException(404, detail=f"Unknown experiment {body.exp_id}. Check the id or wait for the registry sync.")
    if (exp.cv or {}).get("test_sha256") != body.test_sha256:
        raise HTTPException(409, detail="Your local test logits differ from the merged ones. Pull main and re-score.")
    report = registry.validate(body.exp_id)
    if not report.ok:
        raise HTTPException(422, detail="Bundle is invalid: " + "; ".join(report.errors))

    logits = registry.test_logits(body.exp_id)
    predicted_counts = np.bincount(logits.argmax(axis=1), minlength=N_CLASSES).tolist()

    with request.app.state.submit_lock:  # one Kaggle sync + quota decision at a time
        _sync_mirror(conn, kaggle, registry)
        decision = status.quota_status(conn, snapshot.team, member, db.utcnow(), force=body.force)
    prior = status.same_predictions(conn, logits.argmax(axis=1))
    forced = " (forced)" if decision.forced else ""
    return SubmitOut(
        submitted=False,
        description=f"[{member}][{body.exp_id}]{forced} {body.message}",
        decision=QuotaOut(**asdict(decision)),
        predicted_counts=predicted_counts,
        already_submitted=[PriorOut(**asdict(p)) for p in prior],
    )
