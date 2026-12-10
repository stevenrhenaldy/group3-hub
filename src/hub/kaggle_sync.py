r"""Kaggle: list the team's submissions and attribute them to members and experiments.

Members submit with their own Kaggle accounts (`g3 submit` runs their `kaggle` CLI); the hub
only reads: it lists the team's submissions and downloads the files of those it cannot link
by description, using the hub's own Kaggle account (a member of the team).

Public interface (implement exactly):

    @dataclass(frozen=True) RawSubmission
        ref: int; date: datetime (UTC); submitted_by: str (Kaggle username);
        description: str; file_name: str; status: str ("PENDING"/"COMPLETE"/"ERROR");
        public_score: float | None

    class KaggleClient                      the only class touching the `kaggle` package
        __init__(self, settings: Settings)  lazy: authenticate on first use, only ever with the
                                            hub's HUB_KAGGLE_USERNAME / HUB_KAGGLE_KEY
        list_submissions(self, competition) -> list[RawSubmission]
            ALL team submissions, following next_page_token (kagglesdk ApiListSubmissionsRequest,
            page_size=100). Username = submitted_by_ref or submitted_by. Naive datetimes are UTC.
            public_score "" / None -> None, else float.
        download_submission(self, ref) -> str
            The submitted CSV's text (kagglesdk ApiDownloadSubmissionRequest).

    class KaggleError(Exception)

    PREFIX_RE = re.compile(r"^\[(?P<member>[a-z][a-z0-9]{1,15})\]\[(?P<exp_id>[a-z0-9-]+)\]")

    attribute(raw, team, ledger) -> db.SubmissionRow
        Rules 1-2 in docs/ARCHITECTURE.md "Submission attribution". Kaggle usernames compare
        case-insensitively. A prefix member must exist in team.yaml to be used.

    link_by_content(conn, client, snapshot, rows) -> list[db.SubmissionRow]
        Rule 3: for COMPLETE rows whose exp_id is not a merged experiment, download the file
        once (at most MAX_DOWNLOADS_PER_SYNC per call; failures are retried next time), cache
        its labels and link it with hub.matching.best_match.

    needs_experiment(row, snapshot) -> bool
        COMPLETE and either not linked to a merged experiment or linked by a member's answer:
        the submitter (or an admin) is asked which experiment it is on the Submissions page.

    link_by_claim(row, snapshot, exp_id) -> db.SubmissionRow
        Rule 4: the row linked to exp_id by a member's answer.

    sync_submissions(conn, client, snapshot) -> int
        client.list_submissions(snapshot.team.competition) -> attribute each ->
        link_by_content -> link_by_claim for answered rows that still need one ->
        db.upsert_submissions; db.set_meta("kaggle_synced_at", iso now) and
        db.set_meta("kaggle_sync_error", "") on success. Returns the number of rows.
        (Callers record failures in "kaggle_sync_error".)

    todays_counts(rows: Iterable[db.SubmissionRow], now: datetime) -> collections.Counter
        rows with submitted_at >= g3.quota.kaggle_day_start(now) and status != "ERROR",
        keyed by member (None for unattributed).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from g3.config import TeamConfig
from g3.data import test_filenames
from g3.ledger import LedgerEntry
from g3.quota import kaggle_day_start

from hub import db, matching
from hub.config import Settings

log = logging.getLogger("hub")

# Downloads per sync, so a backlog (e.g. the first sync) cannot hold the quota lock for long.
MAX_DOWNLOADS_PER_SYNC = 10

PREFIX_RE = re.compile(r"^\[(?P<member>[a-z][a-z0-9]{1,15})\]\[(?P<exp_id>[a-z0-9-]+)\]")


class KaggleError(Exception):
    pass


# Kaggle issues two kinds of credentials. The legacy key (kaggle.json "key") is 32 hex chars and is
# sent together with the username; anything else is a newer API token (KGAT_...), which carries
# the account itself and is sent as KAGGLE_API_TOKEN.
_LEGACY_KEY_RE = re.compile(r"[0-9a-f]{32}")
_KAGGLE_ENV_VARS = ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")


def kaggle_credentials_env(username: str, key: str) -> dict[str, str]:
    """The environment variables the kaggle package needs for this username and key/token."""
    if _LEGACY_KEY_RE.fullmatch(key):
        return {"KAGGLE_USERNAME": username, "KAGGLE_KEY": key}
    return {"KAGGLE_API_TOKEN": key}


def _http_error_message(exc: BaseException) -> str | None:
    """A readable reason for an HTTP error from the Kaggle API, or None if it is not one."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 401:
        return (
            "Kaggle rejected the hub's credentials (401). Set HUB_KAGGLE_KEY to the legacy key from "
            "kaggle.json or to an API token from kaggle.com/settings -> API, and HUB_KAGGLE_USERNAME "
            "to the same account."
        )
    if status == 403:
        return "Kaggle refused access (403). Has the hub's account joined the competition and accepted its rules?"
    if status is not None:
        return f"Kaggle API error {status}: {exc}"
    return None


@contextmanager
def _kaggle_http_errors() -> Iterator[None]:
    try:
        yield
    except KaggleError:
        raise
    except Exception as exc:
        message = _http_error_message(exc)
        if message is None:
            raise
        raise KaggleError(message) from exc


@dataclass(frozen=True)
class RawSubmission:
    ref: int
    date: datetime
    submitted_by: str
    description: str
    file_name: str
    status: str
    public_score: float | None


class KaggleClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._api: Any = None

    def list_submissions(self, competition: str) -> list[RawSubmission]:
        from kagglesdk.competitions.types.competition_api_service import (
            ApiListSubmissionsRequest,
        )

        raws: list[RawSubmission] = []
        page_token = ""
        with _kaggle_http_errors(), self._authenticated_api().build_kaggle_client() as kaggle:
            while True:
                request = ApiListSubmissionsRequest()
                request.competition_name = competition
                request.page_size = 100
                request.page_token = page_token
                response = kaggle.competitions.competition_api_client.list_submissions(request)
                raws.extend(_to_raw(s) for s in response.submissions)
                page_token = response.next_page_token
                if not page_token:
                    return raws

    def download_submission(self, ref: int) -> str:
        from kagglesdk.competitions.types.competition_api_service import (
            ApiDownloadSubmissionRequest,
        )

        with _kaggle_http_errors(), self._authenticated_api().build_kaggle_client() as kaggle:
            request = ApiDownloadSubmissionRequest()
            request.submission_id = ref
            response = kaggle.competitions.competition_api_client.download_submission(request)
            return response.content.decode("utf-8")

    def _authenticated_api(self) -> Any:
        # Imported here: the kaggle package authenticates on import and needs credentials.
        if self._api is None:
            s = self._settings
            # Only ever the hub's own account: without these settings the kaggle package would
            # silently fall back to whatever ~/.kaggle credentials exist on the machine.
            if not (s.kaggle_username and s.kaggle_key):
                raise KaggleError("Kaggle is not configured on the hub (HUB_KAGGLE_USERNAME / HUB_KAGGLE_KEY).")
            for var in _KAGGLE_ENV_VARS:
                os.environ.pop(var, None)
            os.environ.update(kaggle_credentials_env(s.kaggle_username, s.kaggle_key))
            try:
                # Importing the kaggle package already authenticates; on failure it calls exit(1).
                from kaggle.api.kaggle_api_extended import KaggleApi

                api = KaggleApi()
                api.authenticate()
            except SystemExit:
                raise KaggleError(
                    "Kaggle did not accept the hub's credentials (invalid or expired API token?)."
                ) from None
            account = str(api.config_values.get("username", "")).lower()
            if account and account != s.kaggle_username.lower():
                raise KaggleError(
                    f"The Kaggle token belongs to {account!r} but HUB_KAGGLE_USERNAME is "
                    f"{s.kaggle_username!r}; set them to the same account."
                )
            self._api = api
        return self._api


def _to_raw(submission: Any) -> RawSubmission:
    date = submission.date
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    score = submission.public_score
    return RawSubmission(
        ref=submission.ref,
        date=date,
        submitted_by=submission.submitted_by_ref or submission.submitted_by,
        description=submission.description or "",
        file_name=submission.file_name or "",
        status=submission.status.name,
        public_score=float(score) if score not in ("", None) else None,
    )


def _is_team_member(team: TeamConfig, name: str) -> bool:
    return any(m.name == name for m in team.members)


def attribute(raw: RawSubmission, team: TeamConfig, ledger: list[LedgerEntry]) -> db.SubmissionRow:
    """Decide which member and experiment a Kaggle submission belongs to (rules 1-2)."""
    known = team.member_by_kaggle(raw.submitted_by)
    member = known.name if known else None
    exp_id = linked_by = None

    prefix = PREFIX_RE.match(raw.description)
    if prefix and _is_team_member(team, prefix["member"]):
        exp_id, linked_by = prefix["exp_id"], "prefix"
    else:  # pre-registry submission: exact Kaggle id first, then the file name
        entry = next((e for e in ledger if e.kaggle_ref == raw.ref), None) or next(
            (e for e in ledger if e.file_name is not None and e.file_name == raw.file_name), None
        )
        if entry is not None:
            exp_id, linked_by = entry.exp_id, "ledger"
            if member is None:
                member = entry.member

    return db.SubmissionRow(
        kaggle_ref=raw.ref,
        submitted_at=raw.date,
        kaggle_user=raw.submitted_by,
        member=member,
        exp_id=exp_id,
        description=raw.description,
        file_name=raw.file_name,
        status=raw.status,
        public_score=raw.public_score,
        linked_by=linked_by,
    )


def _fetch_files(conn: sqlite3.Connection, client: KaggleClient, refs: list[int]) -> None:
    """Download and cache the labels of these submissions (failures are retried next sync)."""
    filenames = test_filenames()
    for ref in refs[:MAX_DOWNLOADS_PER_SYNC]:
        try:
            text = client.download_submission(ref)
        except Exception as exc:  # noqa: BLE001 - Kaggle or network trouble: retry at the next sync
            log.warning("could not download Kaggle submission %s: %s", ref, exc)
            continue
        try:
            db.record_submission_file(conn, ref, matching.parse_labels(text, filenames), None)
        except ValueError as exc:  # the file itself is unusable: remember, never download again
            db.record_submission_file(conn, ref, None, str(exc))


def link_by_content(
    conn: sqlite3.Connection, client: KaggleClient, snapshot, rows: list[db.SubmissionRow]
) -> list[db.SubmissionRow]:
    """Rule 3: link submissions without a merged experiment by comparing their labels."""
    unlinked = [r for r in rows if r.status == "COMPLETE" and r.exp_id not in snapshot.experiments]
    if not unlinked:
        return rows
    cached = db.submission_files(conn)
    _fetch_files(conn, client, [r.kaggle_ref for r in unlinked if r.kaggle_ref not in cached])
    cached = db.submission_files(conn)

    candidates = matching.bundle_labels(snapshot)
    linked: dict[int, db.SubmissionRow] = {}
    for row in unlinked:
        labels = cached.get(row.kaggle_ref)
        match = matching.best_match(labels, candidates) if labels else None
        if match is None:
            continue
        owner = snapshot.experiments[match.exp_id].record.owner
        linked[row.kaggle_ref] = dataclasses.replace(
            row, exp_id=match.exp_id, member=row.member or owner,
            linked_by="content", agreement=match.agreement,
        )
    return [linked.get(r.kaggle_ref, r) for r in rows]


def needs_experiment(row: db.SubmissionRow, snapshot) -> bool:
    """Whether to ask the submitter which experiment this is (or let them change the answer)."""
    return row.status == "COMPLETE" and (row.exp_id not in snapshot.experiments or row.linked_by == "member")


def link_by_claim(row: db.SubmissionRow, snapshot, exp_id: str) -> db.SubmissionRow:
    """Rule 4: link to the experiment a member named for this submission."""
    owner = snapshot.experiments[exp_id].record.owner
    return dataclasses.replace(
        row, exp_id=exp_id, member=row.member or owner, linked_by="member", agreement=None
    )


def _apply_claims(conn: sqlite3.Connection, snapshot, rows: list[db.SubmissionRow]) -> list[db.SubmissionRow]:
    claims = db.submission_claims(conn)
    return [
        link_by_claim(r, snapshot, claims[r.kaggle_ref])
        if r.kaggle_ref in claims and r.exp_id not in snapshot.experiments
        and claims[r.kaggle_ref] in snapshot.experiments
        else r
        for r in rows
    ]


def sync_submissions(conn: sqlite3.Connection, client: KaggleClient, snapshot) -> int:
    raws = client.list_submissions(snapshot.team.competition)
    rows = [attribute(raw, snapshot.team, snapshot.ledger) for raw in raws]
    rows = link_by_content(conn, client, snapshot, rows)
    rows = _apply_claims(conn, snapshot, rows)
    count = db.upsert_submissions(conn, rows)
    db.set_meta(conn, "kaggle_synced_at", db.to_iso(db.utcnow()))
    db.set_meta(conn, "kaggle_sync_error", "")
    return count


def todays_counts(rows: Iterable[db.SubmissionRow], now: datetime) -> Counter:
    start = kaggle_day_start(now)
    return Counter(r.member for r in rows if r.submitted_at >= start and r.status != "ERROR")

