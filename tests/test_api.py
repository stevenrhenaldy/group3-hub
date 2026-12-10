from datetime import datetime, timedelta, timezone

import pytest
from g3.quota import kaggle_day_start

from hub import db, storage
from tests.conftest import HUB_KAGGLE_USER, bearer

SHA = "ab" * 32
ALICE_MODEL = "alice-001-base"
BOB_MODEL = "bob-001-other"
ENSEMBLE = "alice-002-ens"


def _test_sha(registry, exp_id: str) -> str:
    return registry.snapshot.experiments[exp_id].cv["test_sha256"]


def _submit_body(registry, **overrides) -> dict:
    body = {"exp_id": ALICE_MODEL, "message": "first try", "test_sha256": _test_sha(registry, ALICE_MODEL)}
    body.update(overrides)
    return body


# ------------------------------------------------------------------ auth and read routes


@pytest.mark.parametrize("path", ["/api/v1/me", "/api/v1/quota", "/api/v1/experiments", "/api/v1/submissions"])
def test_routes_require_a_token(client, path):
    assert client.get(path).status_code == 401
    assert client.get(path, headers=bearer("g3_not-a-real-token")).status_code == 401


def test_me_reports_member_and_admin_flag(client, alice_token, bob_token):
    assert client.get("/api/v1/me", headers=bearer(alice_token)).json() == {"member": "alice", "is_admin": True}
    assert client.get("/api/v1/me", headers=bearer(bob_token)).json() == {"member": "bob", "is_admin": False}


def test_quota_shape(client, alice_token):
    body = client.get("/api/v1/quota", headers=bearer(alice_token)).json()
    assert body["member"] == "alice"
    assert body["allowed"] is True
    assert body["team_daily"] == 20
    assert body["extra_pool"] == 4
    assert body["per_member"] == {"alice": 0, "bob": 0}
    assert body["unattributed"] == 0
    assert {"reason", "team_used", "extras_used", "opens_at", "resets_at", "synced_at"} <= body.keys()


def test_experiments_sorted_by_cv_with_fields(client, alice_token):
    rows = client.get("/api/v1/experiments", headers=bearer(alice_token)).json()
    scores = [r["cv_macro_f1"] for r in rows]
    assert scores == sorted(scores, reverse=True)
    by_id = {r["id"]: r for r in rows}
    assert by_id[ALICE_MODEL]["has_weights"] is True
    assert by_id[BOB_MODEL]["has_weights"] is False
    assert by_id[ALICE_MODEL]["public_best"] == 0.61  # from the pre-registry ledger
    assert set(by_id[ENSEMBLE]) >= {"owner", "kind", "title", "params", "verdict", "tags", "conclusion"}


@pytest.mark.parametrize("limit, status_code", [(0, 422), (501, 422), (1, 200), (500, 200)])
def test_submissions_limit_bounds(client, alice_token, limit, status_code):
    response = client.get(f"/api/v1/submissions?limit={limit}", headers=bearer(alice_token))
    assert response.status_code == status_code


# ------------------------------------------------------------------ weights upload


@pytest.mark.parametrize(
    "body",
    [
        {"exp_id": "Alice-001-base", "filename": "m.pt", "sha256": SHA, "bytes": 10},
        {"exp_id": "alice-001-base", "filename": "../m.pt", "sha256": SHA, "bytes": 10},
        {"exp_id": "alice-001-base", "filename": "m.pt", "sha256": "AB" * 32, "bytes": 10},
        {"exp_id": "alice-001-base", "filename": "m.pt", "sha256": SHA, "bytes": 0},
        {"exp_id": "alice-001-base", "filename": "m.pt", "sha256": SHA, "bytes": storage.MAX_BYTES + 1},
    ],
)
def test_presign_rejects_bad_input(client, alice_token, body):
    response = client.post("/api/v1/weights/presign", json=body, headers=bearer(alice_token))
    assert response.status_code == 400
    assert response.json()["detail"]


def test_presign_forbidden_for_other_owner(client, bob_token):
    body = {"exp_id": ALICE_MODEL, "filename": "m.pt", "sha256": SHA, "bytes": 10}
    assert client.post("/api/v1/weights/presign", json=body, headers=bearer(bob_token)).status_code == 403


def test_presign_new_object_returns_put_url(client, alice_token, fake_storage):
    body = {"exp_id": ALICE_MODEL, "filename": "m.pt", "sha256": SHA, "bytes": 10}
    response = client.post("/api/v1/weights/presign", json=body, headers=bearer(alice_token))
    assert response.status_code == 200
    out = response.json()
    key = f"weights/alice/{ALICE_MODEL}/{SHA}/m.pt"
    assert out["exists"] is False
    assert out["key"] == key
    assert out["url"].startswith("https://r2.test/put/")
    assert "x-amz-checksum-sha256" in out["headers"]
    assert out["entry"] == {"name": "m.pt", "sha256": SHA, "bytes": 10, "key": key}


def test_presign_existing_object_is_recorded(client, alice_token, fake_storage, conn):
    key = f"weights/alice/{ALICE_MODEL}/{SHA}/m.pt"
    fake_storage.objects[key] = 10
    body = {"exp_id": ALICE_MODEL, "filename": "m.pt", "sha256": SHA, "bytes": 10}
    out = client.post("/api/v1/weights/presign", json=body, headers=bearer(alice_token)).json()
    assert out["exists"] is True
    assert out["url"] is None
    assert [w.key for w in db.list_weights(conn, ALICE_MODEL)] == [key]


def test_complete_requires_upload_first(client, alice_token):
    key = f"weights/alice/{ALICE_MODEL}/{SHA}/m.pt"
    response = client.post("/api/v1/weights/complete", json={"key": key}, headers=bearer(alice_token))
    assert response.status_code == 404


def test_complete_records_uploaded_object(client, alice_token, fake_storage, conn):
    key = f"weights/alice/{ALICE_MODEL}/{SHA}/m.pt"
    fake_storage.objects[key] = 10
    response = client.post("/api/v1/weights/complete", json={"key": key}, headers=bearer(alice_token))
    assert response.status_code == 200
    assert response.json() == {"name": "m.pt", "sha256": SHA, "bytes": 10, "key": key}
    assert [w.name for w in db.list_weights(conn, ALICE_MODEL)] == ["m.pt"]


@pytest.mark.parametrize(
    "key",
    [
        f"weights/alice/{ALICE_MODEL}/{SHA}/m.pt/extra",
        f"weights/bob/{ALICE_MODEL}/{SHA}/m.pt",
        f"weights/alice/{ALICE_MODEL}/{SHA}/../m.pt",
    ],
)
def test_complete_rejects_malformed_key(client, alice_token, key):
    response = client.post("/api/v1/weights/complete", json={"key": key}, headers=bearer(alice_token))
    assert response.status_code == 400


def test_complete_forbidden_for_other_owner(client, bob_token, fake_storage):
    key = f"weights/alice/{ALICE_MODEL}/{SHA}/m.pt"
    fake_storage.objects[key] = 10
    response = client.post("/api/v1/weights/complete", json={"key": key}, headers=bearer(bob_token))
    assert response.status_code == 403


# ------------------------------------------------------------------ weights download


def test_download_model_weights(client, alice_token):
    response = client.get(f"/api/v1/experiments/{ALICE_MODEL}/weights", headers=bearer(alice_token))
    assert response.status_code == 200
    body = response.json()
    assert body["exp_id"] == ALICE_MODEL
    [file] = body["files"]
    assert file["exp_id"] == ALICE_MODEL
    assert file["name"] == "model_u1.pt"
    assert file["url"] == f"https://r2.test/get/{file['key']}"


def test_download_ensemble_fails_when_a_component_has_no_weights(client, alice_token):
    response = client.get(f"/api/v1/experiments/{ENSEMBLE}/weights", headers=bearer(alice_token))
    assert response.status_code == 409
    assert BOB_MODEL in response.json()["detail"]


def test_download_unknown_experiment(client, alice_token):
    response = client.get("/api/v1/experiments/alice-999-nope/weights", headers=bearer(alice_token))
    assert response.status_code == 404


# ------------------------------------------------------------------ submissions


def test_submit_unknown_experiment(client, alice_token, registry):
    body = _submit_body(registry, exp_id="alice-999-nope")
    response = client.post("/api/v1/submissions", json=body, headers=bearer(alice_token))
    assert response.status_code == 404


def test_submit_wrong_test_sha_is_conflict(client, alice_token):
    body = {"exp_id": ALICE_MODEL, "message": "x", "test_sha256": "0" * 64}
    response = client.post("/api/v1/submissions", json=body, headers=bearer(alice_token))
    assert response.status_code == 409


def test_submit_rejects_long_message(client, alice_token, registry):
    body = _submit_body(registry, message="x" * 201)
    response = client.post("/api/v1/submissions", json=body, headers=bearer(alice_token))
    assert response.status_code == 422


def test_dry_run_returns_decision_without_submitting(client, alice_token, registry, fake_kaggle):
    body = _submit_body(registry, dry_run=True)
    response = client.post("/api/v1/submissions", json=body, headers=bearer(alice_token))
    assert response.status_code == 200
    out = response.json()
    assert out["submitted"] is False
    assert out["description"] == f"[alice][{ALICE_MODEL}] first try"
    assert out["decision"]["allowed"] is True
    assert len(out["predicted_counts"]) == 5
    assert sum(out["predicted_counts"]) == 2619
    assert fake_kaggle.submitted == []


def test_real_submit_uploads_csv_and_attributes_it(client, alice_token, registry, fake_kaggle, conn):
    body = _submit_body(registry)
    response = client.post("/api/v1/submissions", json=body, headers=bearer(alice_token))
    assert response.status_code == 200
    out = response.json()
    assert out["submitted"] is True
    assert out["description"].startswith(f"[alice][{ALICE_MODEL}] ")

    [sent] = fake_kaggle.submitted
    assert sent["file_name"] == "3_submission.csv"
    assert sent["competition"] == registry.snapshot.team.competition
    assert len(sent["csv"].splitlines()) == 2620  # header + 2619 test rows
    assert sent["description"] == out["description"]

    # The fresh sync after submitting attributes the new Kaggle entry to alice.
    mine = [r for r in db.list_submissions(conn, exp_id=ALICE_MODEL) if r.member == "alice"]
    assert len(mine) == 1


def test_dry_run_reports_refusal_instead_of_failing(client, alice_token, registry, fake_kaggle):
    day_start = kaggle_day_start(datetime.now(timezone.utc))
    for _ in range(20):  # team_daily = 20: fill today's team limit
        fake_kaggle.add("bobk", f"[bob][{BOB_MODEL}] filler", when=day_start)

    body = _submit_body(registry, dry_run=True)
    response = client.post("/api/v1/submissions", json=body, headers=bearer(alice_token))
    assert response.status_code == 200
    out = response.json()
    assert out["submitted"] is False
    assert out["decision"]["allowed"] is False
    assert "team limit" in out["decision"]["reason"]
    assert fake_kaggle.submitted == []


def test_submit_refused_when_team_quota_is_full(client, alice_token, registry, fake_kaggle):
    day_start = kaggle_day_start(datetime.now(timezone.utc))
    for _ in range(20):  # team_daily = 20: fill today's team limit
        fake_kaggle.add("bobk", f"[bob][{BOB_MODEL}] filler", when=day_start)

    response = client.post("/api/v1/submissions", json=_submit_body(registry), headers=bearer(alice_token))
    assert response.status_code == 429
    assert "team limit reached" in response.json()["detail"]
    assert fake_kaggle.submitted == []


def test_kaggle_failure_is_503(client, alice_token, registry, fake_kaggle):
    fake_kaggle.fail_with = RuntimeError("Kaggle is down")
    response = client.post("/api/v1/submissions", json=_submit_body(registry), headers=bearer(alice_token))
    assert response.status_code == 503
    assert response.json()["detail"] == "Kaggle error: Kaggle is down"


def test_weights_endpoints_answer_503_when_r2_is_not_configured(settings, registry, alice_token):
    from fastapi.testclient import TestClient

    from hub.main import create_app
    from hub.storage import Storage

    app = create_app(settings, registry=registry, storage=Storage(settings))  # no HUB_R2_* set
    with TestClient(app) as c:
        body = {"exp_id": "alice-001-base", "filename": "m.pt", "sha256": "b" * 64, "bytes": 10}
        response = c.post("/api/v1/weights/presign", json=body, headers=bearer(alice_token))
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]


# ------------------------------------------------------------------ --force


@pytest.fixture
def morning(monkeypatch):
    """A fixed time before the 21:00 Taipei open time, so the per-member rules apply."""
    now = kaggle_day_start(datetime.now(timezone.utc)) + timedelta(hours=2)  # 10:00 Taipei
    monkeypatch.setattr(db, "utcnow", lambda: now)
    return now


def _alice_used_her_share(fake_kaggle, when):
    for i in range(3):  # 2 guaranteed + her one extra-pool slot
        fake_kaggle.add(HUB_KAGGLE_USER, f"[alice][{ALICE_MODEL}] earlier {i}", when=when)


def test_over_share_is_refused_without_force(client, alice_token, registry, fake_kaggle, morning):
    _alice_used_her_share(fake_kaggle, morning)
    response = client.post("/api/v1/submissions", json=_submit_body(registry), headers=bearer(alice_token))
    assert response.status_code == 429
    assert "one extra-pool slot" in response.json()["detail"]
    assert fake_kaggle.submitted == []


def test_force_dry_run_reports_forced_decision(client, alice_token, registry, fake_kaggle, morning):
    _alice_used_her_share(fake_kaggle, morning)
    body = _submit_body(registry, dry_run=True, force=True)
    out = client.post("/api/v1/submissions", json=body, headers=bearer(alice_token)).json()
    assert out["decision"]["allowed"] is True
    assert out["decision"]["forced"] is True
    assert out["decision"]["reason"].startswith("forced: ")
    assert out["description"] == f"[alice][{ALICE_MODEL}] (forced) first try"
    assert fake_kaggle.submitted == []


def test_force_submits_marked_and_still_attributed(client, alice_token, registry, fake_kaggle, conn, morning):
    _alice_used_her_share(fake_kaggle, morning)
    body = _submit_body(registry, force=True)
    response = client.post("/api/v1/submissions", json=body, headers=bearer(alice_token))
    assert response.status_code == 200
    [sent] = fake_kaggle.submitted
    assert sent["description"] == f"[alice][{ALICE_MODEL}] (forced) first try"
    mine = [r for r in db.list_submissions(conn, exp_id=ALICE_MODEL) if r.member == "alice"]
    assert len(mine) == 4


def test_force_is_a_no_op_when_allowed_anyway(client, alice_token, registry, fake_kaggle, morning):
    body = _submit_body(registry, dry_run=True, force=True)
    out = client.post("/api/v1/submissions", json=body, headers=bearer(alice_token)).json()
    assert out["decision"]["forced"] is False
    assert out["description"] == f"[alice][{ALICE_MODEL}] first try"


def test_force_never_exceeds_the_team_limit(client, alice_token, registry, fake_kaggle, morning):
    for _ in range(20):
        fake_kaggle.add("bobk", f"[bob][{BOB_MODEL}] filler", when=morning)
    body = _submit_body(registry, force=True)
    response = client.post("/api/v1/submissions", json=body, headers=bearer(alice_token))
    assert response.status_code == 429
    assert "team limit reached" in response.json()["detail"]
    assert fake_kaggle.submitted == []
