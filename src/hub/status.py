"""Read models shared by the API and the web pages, so both show the same numbers."""

from __future__ import annotations

import functools
import importlib.util
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import g3.data
import numpy as np
from g3.config import TeamConfig
from g3.quota import decide, kaggle_day_start

from hub import db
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


def public_best_scores(conn: sqlite3.Connection, snapshot: Snapshot) -> dict[str, float]:
    """Best public score per experiment: synced submissions plus the pre-registry ledger."""
    best = dict(db.best_public_scores(conn))
    for entry in snapshot.ledger:
        if entry.public_score is not None:
            best[entry.exp_id] = max(entry.public_score, best.get(entry.exp_id, float("-inf")))
    return best


def _has_weights(snapshot: Snapshot, exp_id: str) -> bool:
    exp = snapshot.experiments.get(exp_id)
    if exp is None:
        return False
    if exp.record.kind == "model":
        return bool(exp.weights and exp.weights.get("files"))
    return all(_has_weights(snapshot, c.id) for c in exp.record.components)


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
            has_weights=_has_weights(snapshot, exp_id),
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
