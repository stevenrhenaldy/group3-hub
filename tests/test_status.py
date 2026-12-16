from datetime import datetime, timedelta, timezone

import pytest
import yaml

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


def _labels(registry, exp_id: str) -> str:
    return "".join(map(str, registry.test_logits(exp_id).argmax(axis=1)))


def _row(ref: int, exp_id: str | None, status_: str = "COMPLETE", score: float | None = 0.7) -> db.SubmissionRow:
    return db.SubmissionRow(
        kaggle_ref=ref, submitted_at=db.utcnow(), kaggle_user="k", member="bob", exp_id=exp_id,
        description="", file_name="f.csv", status=status_, public_score=score,
    )


def test_same_predictions_finds_identical_files_and_skips_failed_ones(conn, registry):
    labels = _labels(registry, "alice-001-base")
    nearly = ("1" if labels[0] == "0" else "0") + labels[1:]  # one row differs
    db.upsert_submissions(conn, [_row(1, None), _row(2, "bob-001-other"), _row(3, None, "ERROR"), _row(4, None)])
    db.record_submission_file(conn, 1, labels, None)
    db.record_submission_file(conn, 2, nearly, None)
    db.record_submission_file(conn, 3, labels, None)
    db.record_submission_file(conn, 4, _labels(registry, "bob-001-other"), None)
    db.record_submission_file(conn, 5, labels, None)  # file without a submission row

    found = status.same_predictions(conn, registry.test_logits("alice-001-base").argmax(axis=1))
    assert [(p.kaggle_ref, p.exp_id) for p in found] == [(1, None), (2, "bob-001-other")]
    assert found[0].agreement == 1.0 and found[1].agreement == pytest.approx(2618 / 2619)


def test_missing_weights_follows_ensemble_components(registry):
    snapshot = registry.snapshot
    assert status.missing_weights(snapshot, "alice-001-base") == []
    assert status.missing_weights(snapshot, "bob-001-other") == ["bob-001-other"]
    assert status.missing_weights(snapshot, "alice-002-ens") == ["bob-001-other"]
    assert status.missing_weights(snapshot, "nobody-001-gone") == ["nobody-001-gone"]


def test_final_status_lists_candidates_and_what_they_need(conn, registry, fake_registry):
    (fake_registry / "results" / "alice" / "alice-001-base" / "code" / "inference.py").write_text("print(1)\n")
    snapshot = registry.snapshot
    final = status.final_status(conn, snapshot)

    ids = [c.id for c in final.candidates]
    scores = [c.cv_macro_f1 for c in final.candidates]
    assert sorted(ids) == sorted(snapshot.experiments) and scores == sorted(scores, reverse=True)
    by_id = {c.id: c for c in final.candidates}
    assert by_id["alice-001-base"].ready and by_id["alice-001-base"].public_best == 0.61
    assert not by_id["alice-002-ens"].ready and by_id["alice-002-ens"].missing_weights == ["bob-001-other"]
    assert final.candidates[0].vs_leader is None
    assert all(c.vs_leader is not None for c in final.candidates[1:])
    assert final.missing_by_owner == {"bob": ["bob-001-other"]}
    assert final.agreement_ids == ids
    assert [final.agreement[i][i] for i in range(3)] == [1.0, 1.0, 1.0]
    assert final.agreement[0][1] == final.agreement[1][0] < 1.0
    assert final.deadline == snapshot.team.final_deadline


def test_final_status_flags_models_over_the_parameter_limit(conn, registry, fake_registry):
    record_path = fake_registry / "results" / "bob" / "bob-001-other" / "record.yaml"
    record = yaml.safe_load(record_path.read_text())
    record["params"] = registry.snapshot.team.limits.max_params + 1
    record_path.write_text(yaml.safe_dump(record))
    by_id = {c.id: c for c in status.final_status(conn, registry.load()).candidates}
    assert by_id["bob-001-other"].over_limit and not by_id["alice-001-base"].over_limit


# ------------------------------------------------------------------ waiting on


def _todos(conn, snapshot) -> dict[str, status.MemberTodo]:
    return {t.member: t for t in status.waiting_on(conn, snapshot)}


def test_waiting_on_lists_weights_the_shortlist_needs_and_unlinked_submissions(conn, registry):
    db.upsert_submissions(conn, [_row(1, None), _row(2, "bob-001-other"), _row(3, None, "ERROR")])
    todos = _todos(conn, registry.snapshot)
    # alice-001-base has its weights; alice-002-ens waits for bob's model, not for alice.
    assert [m.id for m in todos["bob"].needed] == ["bob-001-other"]
    assert todos["bob"].other == [] and not todos["bob"].needed[0].uploaded
    assert sum(t.unlinked for t in todos.values()) == 1  # linked and failed ones do not count
    assert all(not t.needed for name, t in todos.items() if name != "bob")


def test_waiting_on_puts_models_outside_the_shortlist_in_other(conn, registry, monkeypatch):
    monkeypatch.setattr(status, "FINAL_SHORTLIST", 0)
    bob = _todos(conn, registry.snapshot)["bob"]
    assert bob.needed == [] and [m.id for m in bob.other] == ["bob-001-other"]


def test_waiting_on_knows_when_only_the_weights_json_pr_is_missing(conn, registry):
    db.record_weight(conn, db.WeightRow(
        key="weights/bob/bob-001-other/x/m.pt", exp_id="bob-001-other", member="bob", name="m.pt",
        sha256="a" * 64, bytes=1, uploaded_at=db.utcnow()))
    assert _todos(conn, registry.snapshot)["bob"].needed[0].uploaded


def test_waiting_on_is_empty_once_everything_is_done(conn, registry, fake_registry):
    folder = fake_registry / "results"
    (folder / "bob" / "bob-001-other" / "weights.json").write_text(
        (folder / "alice" / "alice-001-base" / "weights.json").read_text())
    assert status.waiting_on(conn, registry.load()) == []
