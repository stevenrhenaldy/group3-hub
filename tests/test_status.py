from datetime import datetime, timedelta, timezone

import pytest

from hub import db, kaggle_sync, status
from tests.conftest import HUB_KAGGLE_USER


def _sync(conn, registry, fake_kaggle):
    kaggle_sync.sync_submissions(conn, fake_kaggle, registry.snapshot)


def test_quota_counts_today_per_member(conn, registry, fake_kaggle):
    now = datetime.now(timezone.utc)
    fake_kaggle.add("bobk", "[bob][bob-001-other] try", when=now)
    # Counted for whoever submitted it (alice's account), whatever the prefix says.
    fake_kaggle.add(HUB_KAGGLE_USER, "[bob][bob-001-other] from alice's account", when=now)
    fake_kaggle.add("stranger", "manual", when=now)
    fake_kaggle.add("bobk", "errored", status="ERROR", when=now)
    fake_kaggle.add("bobk", "yesterday", when=now - timedelta(days=2))
    _sync(conn, registry, fake_kaggle)

    q = status.quota_status(conn, registry.snapshot.team, "bob", now)
    assert q.per_member == {"alice": 1, "bob": 1}
    assert q.unattributed == 1
    assert q.team_used == 3
    assert q.synced_at is not None


def test_public_best_merges_ledger_and_submissions(conn, registry, fake_kaggle):
    fake_kaggle.add("bobk", "[bob][bob-001-other] a", score=0.5)
    fake_kaggle.add("bobk", "[bob][bob-001-other] b", score=0.7)
    fake_kaggle.add(HUB_KAGGLE_USER, "[alice][alice-001-base] c", score=0.6)
    _sync(conn, registry, fake_kaggle)

    best = status.public_best_scores(conn, registry.snapshot)
    assert best["bob-001-other"] == 0.7
    assert best["alice-001-base"] == 0.61  # ledger score beats the synced 0.6


def test_experiment_summaries_sorted_with_weights_flag(conn, registry):
    rows = status.experiment_summaries(conn, registry.snapshot)
    assert [r.cv_macro_f1 for r in rows] == sorted((r.cv_macro_f1 for r in rows), reverse=True)
    flags = {r.id: r.has_weights for r in rows}
    assert flags == {"alice-001-base": True, "bob-001-other": False, "alice-002-ens": False}


def _summary(exp_id, cv, public):
    return status.ExperimentSummary(
        id=exp_id, owner="bob", kind="model", title="", cv_macro_f1=cv, public_best=public,
        params=1, verdict="neutral", tags=[], conclusion="", has_weights=False,
    )


def test_ranked_by_either_score_with_ties_and_missing_scores_last():
    rows = [_summary("a", 0.60, None), _summary("b", 0.65, 0.70), _summary("c", None, 0.73),
            _summary("d", 0.60, 0.72), _summary("e", 0.62, 0.70)]
    assert [r.id for r in status.ranked(rows, "cv")] == ["b", "e", "d", "a", "c"]
    assert [r.id for r in status.ranked(rows, "public")] == ["c", "d", "b", "e", "a"]


def test_benchmark_compares_with_the_best_other_experiment(registry):
    snapshot = registry.snapshot
    scores = {e: x.cv["macro_f1"] for e, x in snapshot.experiments.items()}
    leader = max(scores, key=scores.get)
    other = min(scores, key=scores.get)

    bench = status.benchmark(snapshot, other)
    assert (bench.other, bench.is_leader) == (leader, False)
    assert bench.comparison.delta == pytest.approx(scores[other] - scores[leader], abs=1e-4)
    assert status.benchmark(snapshot, leader).is_leader
    assert status.benchmark(snapshot, other) is not None  # cached second call
