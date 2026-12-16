"""Read models shared by the API and the web pages, so both show the same numbers."""

from __future__ import annotations

import functools
import importlib.util
import logging
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import g3.data
import numpy as np
from g3.config import TeamConfig
from g3.quota import decide, kaggle_day_start

from hub import db, matching
from hub.kaggle_sync import todays_counts
from hub.registry import Snapshot

log = logging.getLogger("hub")


@dataclass(frozen=True)
class QuotaStatus:
    member: str
    allowed: bool
    reason: str
    team_used: int
    team_daily: int
    extras_used: int
    extra_pool: int
    per_member: dict[str, int]  # every team member, 0 included
    unattributed: int
    opens_at: datetime
    resets_at: datetime
    synced_at: str | None  # when the Kaggle mirror was last refreshed
    forced: bool = False  # allowed only because the member passed --force


@dataclass(frozen=True)
class ExperimentSummary:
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


def quota_status(
    conn: sqlite3.Connection, team: TeamConfig, member: str, now: datetime, *, force: bool = False
) -> QuotaStatus:
    """Today's quota for `member`, from the synced submission mirror.

    `force` lets the member go past their daily share (see g3.quota.decide), never the team limit.
    """
    counts = todays_counts(db.list_submissions(conn, since=kaggle_day_start(now)), now)
    decision = decide(team.quota, counts, member, now, force=force)
    return QuotaStatus(
        member=member,
        allowed=decision.allowed,
        reason=decision.reason,
        team_used=decision.team_used,
        team_daily=team.quota.team_daily,
        extras_used=decision.extras_used,
        extra_pool=team.quota.extra_pool,
        per_member={m.name: counts.get(m.name, 0) for m in team.members},
        unattributed=counts.get(None, 0),
        opens_at=decision.opens_at_utc,
        resets_at=decision.resets_at_utc,
        synced_at=db.get_meta(conn, "kaggle_synced_at"),
        forced=decision.forced,
    )


@dataclass(frozen=True)
class PriorSubmission:
    """A submission already on Kaggle whose file has (nearly) the same predictions."""
    kaggle_ref: int
    submitted_at: datetime
    member: str | None
    exp_id: str | None
    public_score: float | None
    status: str
    agreement: float  # share of test rows with the same label


def same_predictions(conn: sqlite3.Connection, labels: np.ndarray) -> list[PriorSubmission]:
    """Submissions whose downloaded file agrees with `labels` on at least matching.MIN_AGREEMENT
    of the test rows: uploading these labels again would only repeat a known score.
    Failed (ERROR) submissions are left out. Closest first, then newest."""
    found = []
    for kaggle_ref, text in db.submission_files(conn).items():
        if not text or len(text) != len(labels):
            continue
        agreement = float(np.mean(matching.decode(text) == labels))
        row = db.get_submission(conn, kaggle_ref) if agreement >= matching.MIN_AGREEMENT else None
        if row is None or row.status == "ERROR":
            continue
        found.append(PriorSubmission(
            kaggle_ref=row.kaggle_ref, submitted_at=row.submitted_at, member=row.member,
            exp_id=row.exp_id, public_score=row.public_score, status=row.status, agreement=agreement,
        ))
    return sorted(found, key=lambda p: (-p.agreement, -p.submitted_at.timestamp()))


def public_best_scores(conn: sqlite3.Connection, snapshot: Snapshot) -> dict[str, float]:
    """Best public score per experiment: synced submissions plus the pre-registry ledger."""
    best = dict(db.best_public_scores(conn))
    for entry in snapshot.ledger:
        if entry.public_score is not None:
            best[entry.exp_id] = max(entry.public_score, best.get(entry.exp_id, float("-inf")))
    return best


def experiment_summaries(conn: sqlite3.Connection, snapshot: Snapshot) -> list[ExperimentSummary]:
    """All merged experiments, best CV first (experiments without cv.json last)."""
    public = public_best_scores(conn, snapshot)
    rows = [
        ExperimentSummary(
            id=exp_id,
            owner=exp.record.owner,
            kind=exp.record.kind,
            title=exp.record.title,
            cv_macro_f1=(exp.cv or {}).get("macro_f1"),
            public_best=public.get(exp_id),
            params=exp.record.params,
            verdict=exp.record.verdict,
            tags=list(exp.record.tags),
            conclusion=" ".join(exp.record.conclusion.split()),
            has_weights=not missing_weights(snapshot, exp_id),
        )
        for exp_id, exp in snapshot.experiments.items()
    ]
    return ranked(rows, "cv")


RANKINGS = {"cv": ("cv_macro_f1", "public_best"), "public": ("public_best", "cv_macro_f1")}


def ranked(rows: list[ExperimentSummary], by: str) -> list[ExperimentSummary]:
    """Best first by "cv" or "public" score; ties broken by the other score; no score last."""
    first, second = RANKINGS[by]

    def key(row: ExperimentSummary) -> tuple:
        a, b = getattr(row, first), getattr(row, second)
        return (a is None, -(a or 0.0), b is None, -(b or 0.0), row.id)

    return sorted(rows, key=key)


@dataclass(frozen=True)
class Benchmark:
    """An experiment compared with the best other experiment by CV (g3.compare)."""
    other: str  # the best CV experiment, or the runner-up when this one is the best
    is_leader: bool  # this experiment has the best CV
    comparison: Any  # g3.compare.Comparison: this experiment (a) vs other (b)


def benchmark(snapshot: Snapshot, exp_id: str) -> Benchmark | None:
    """Paired CV comparison of exp_id with the best other experiment by CV; None if impossible."""
    if importlib.util.find_spec("g3.compare") is None:  # registry checkout older than g3 compare
        return None
    scores = {
        eid: (exp.cv or {}).get("macro_f1") for eid, exp in snapshot.experiments.items()
    }
    others = [(f1, eid) for eid, f1 in scores.items() if eid != exp_id and f1 is not None]
    mine = snapshot.experiments[exp_id]
    if not others or scores[exp_id] is None:
        return None
    best_f1, other = max(others)
    theirs = snapshot.experiments[other]
    try:
        comparison = _compare_bundles(
            mine.path, (mine.cv or {}).get("oof_sha256"), theirs.path, (theirs.cv or {}).get("oof_sha256")
        )
    except (OSError, ValueError) as exc:
        log.warning("cannot compare %s with %s: %s", exp_id, other, exc)
        return None
    return Benchmark(other=other, is_leader=scores[exp_id] >= best_f1, comparison=comparison)


@functools.lru_cache(maxsize=256)
def _compare_bundles(path_a: Path, sha_a: str | None, path_b: Path, sha_b: str | None):
    """Cached by the logits' sha256 (from cv.json), so a changed bundle is compared afresh."""
    from g3.compare import compare

    oof_a = np.load(path_a / "oof_logits.npy", allow_pickle=False)
    oof_b = np.load(path_b / "oof_logits.npy", allow_pickle=False)
    return compare(oof_a, oof_b, g3.data.load_folds())


# --------------------------------------------------------------------------- final package

FINAL_SHORTLIST = 10  # best experiments by CV shown on the final page
AGREEMENT_SIZE = 8  # of those, how many go into the agreement matrix


@dataclass(frozen=True)
class Candidate:
    """One experiment that could be a final pick, and what it still needs."""
    id: str
    owner: str
    kind: str
    cv_macro_f1: float
    public_best: float | None
    params: int
    over_limit: bool  # more parameters than team.limits.max_params
    missing_weights: list[str]  # model ids (itself or its components) without weights.json
    has_inference: bool  # code/ holds an inference*.py script
    vs_leader: Any  # g3.compare.Comparison with the first candidate; None for the first

    @property
    def ready(self) -> bool:
        return not self.missing_weights and self.has_inference and not self.over_limit


@dataclass(frozen=True)
class FinalStatus:
    candidates: list[Candidate]
    missing_by_owner: dict[str, list[str]]  # who still has to `g3 upload` which model
    agreement_ids: list[str]
    agreement: list[list[float]]  # share of test rows where two candidates predict the same class
    deadline: datetime | None


def missing_weights(snapshot: Snapshot, exp_id: str) -> list[str]:
    """Model ids whose weights an experiment needs but that have no weights.json."""
    exp = snapshot.experiments.get(exp_id)
    if exp is None:
        return [exp_id]
    if exp.record.kind == "model":
        return [] if exp.weights and exp.weights.get("files") else [exp_id]
    missing: list[str] = []
    for component in exp.record.components:
        missing += [m for m in missing_weights(snapshot, component.id) if m not in missing]
    return missing


def _has_inference(path: Path) -> bool:
    return any((path / "code").rglob("inference*.py"))


def _shortlist(snapshot: Snapshot) -> list[tuple[float, str]]:
    """(CV, id) of the FINAL_SHORTLIST best experiments, best first."""
    return sorted(
        ((exp.cv["macro_f1"], exp_id) for exp_id, exp in snapshot.experiments.items()
         if (exp.cv or {}).get("macro_f1") is not None),
        key=lambda item: (-item[0], item[1]),
    )[:FINAL_SHORTLIST]


def final_status(conn: sqlite3.Connection, snapshot: Snapshot) -> FinalStatus:
    """The shortlist for the final two picks (best CV first) and what each one still needs."""
    public = public_best_scores(conn, snapshot)
    scored = _shortlist(snapshot)
    candidates = []
    leader = snapshot.experiments[scored[0][1]] if scored else None
    for f1, exp_id in scored:
        exp = snapshot.experiments[exp_id]
        vs_leader = None
        if exp is not leader:
            try:
                vs_leader = _compare_bundles(exp.path, exp.cv.get("oof_sha256"), leader.path, leader.cv.get("oof_sha256"))
            except (OSError, ValueError) as exc:
                log.warning("cannot compare %s with %s: %s", exp_id, leader.record.id, exc)
        candidates.append(Candidate(
            id=exp_id, owner=exp.record.owner, kind=exp.record.kind, cv_macro_f1=f1,
            public_best=public.get(exp_id), params=exp.record.params,
            over_limit=exp.record.params > snapshot.team.limits.max_params,
            missing_weights=missing_weights(snapshot, exp_id),
            has_inference=_has_inference(exp.path), vs_leader=vs_leader,
        ))

    missing_by_owner: dict[str, list[str]] = {}
    for candidate in candidates:
        for model_id in candidate.missing_weights:
            owner = model_id.split("-", 1)[0]
            if model_id not in missing_by_owner.setdefault(owner, []):
                missing_by_owner[owner].append(model_id)

    ids, labels = [], []
    for candidate in candidates[:AGREEMENT_SIZE]:
        try:
            logits = np.load(snapshot.experiments[candidate.id].path / "test_logits.npy", allow_pickle=False)
        except (OSError, ValueError) as exc:
            log.warning("cannot read test logits of %s: %s", candidate.id, exc)
            continue
        ids.append(candidate.id)
        labels.append(logits.argmax(axis=1))
    agreement = [[float(np.mean(a == b)) for b in labels] for a in labels]
    return FinalStatus(
        candidates=candidates,
        missing_by_owner=dict(sorted(missing_by_owner.items())),
        agreement_ids=ids,
        agreement=agreement,
        deadline=snapshot.team.final_deadline,
    )


# --------------------------------------------------------------------------- waiting on


@dataclass(frozen=True)
class MissingWeights:
    """A model without weights.json in the registry."""
    id: str
    cv_macro_f1: float | None
    uploaded: bool  # the files are in R2, only the PR with weights.json is missing


@dataclass(frozen=True)
class MemberTodo:
    """What the team is waiting for from one member."""
    member: str
    needed: list[MissingWeights]  # used by the final shortlist: upload these first
    other: list[MissingWeights]  # the member's other models
    unlinked: int  # submissions not linked to a merged experiment


def waiting_on(conn: sqlite3.Connection, snapshot: Snapshot) -> list[MemberTodo]:
    """Members with something left to do; those holding up the final shortlist come first."""
    needed = {model for _, exp_id in _shortlist(snapshot) for model in missing_weights(snapshot, exp_id)}
    models = needed | {
        exp_id for exp_id, exp in snapshot.experiments.items()
        if exp.record.kind == "model" and missing_weights(snapshot, exp_id)
    }
    unlinked = Counter(
        row.member for row in db.list_submissions(conn)
        if row.member and row.status == "COMPLETE" and row.exp_id not in snapshot.experiments
    )

    by_owner: dict[str, list[MissingWeights]] = {}
    for model_id in models:
        exp = snapshot.experiments.get(model_id)  # None: an ensemble's component that is not merged
        by_owner.setdefault(model_id.split("-", 1)[0], []).append(MissingWeights(
            id=model_id, cv_macro_f1=(exp.cv or {}).get("macro_f1") if exp else None,
            uploaded=bool(db.list_weights(conn, model_id)),
        ))

    todos = []
    for member in by_owner.keys() | unlinked.keys():
        missing = sorted(by_owner.get(member, []), key=lambda m: (-(m.cv_macro_f1 or 0.0), m.id))
        todos.append(MemberTodo(
            member=member,
            needed=[m for m in missing if m.id in needed],
            other=[m for m in missing if m.id not in needed],
            unlinked=unlinked[member],
        ))
    return sorted(todos, key=lambda t: (-len(t.needed), -len(t.other), -t.unlinked, t.member))
