import pytest
from fastapi.testclient import TestClient

from hub import db, main


@pytest.fixture
def started_jobs(monkeypatch):
    """Run the lifespan with background tasks on, without git or real loops."""
    names: list[str] = []

    async def fake_every(seconds, job, app, name):
        names.append(name)

    monkeypatch.setattr(main, "_sync_registry", lambda app: None)
    monkeypatch.setattr(main, "_every", fake_every)
    return names


def _start(settings, registry, fake_storage, fake_kaggle, **overrides):
    app = main.create_app(
        settings.model_copy(update={"background_tasks": True, **overrides}),
        registry=registry, storage=fake_storage, kaggle=fake_kaggle,
    )
    with TestClient(app):
        pass


def test_kaggle_sync_skipped_and_reported_when_not_configured(
    settings, registry, fake_storage, fake_kaggle, conn, started_jobs
):
    _start(settings, registry, fake_storage, fake_kaggle, kaggle_key="")
    assert started_jobs == ["registry sync"]
    assert "not configured" in db.get_meta(conn, "kaggle_sync_error")


def test_kaggle_sync_runs_when_configured(settings, registry, fake_storage, fake_kaggle, started_jobs):
    _start(settings, registry, fake_storage, fake_kaggle, kaggle_key="secret")
    assert started_jobs == ["registry sync", "kaggle sync"]


@pytest.fixture
def gated_client(settings, registry, fake_storage, fake_kaggle):
    app = main.create_app(
        settings.model_copy(update={"allowed_countries": "tw, jp"}),
        registry=registry, storage=fake_storage, kaggle=fake_kaggle,
    )
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize(("headers", "status"), [
    ({"CF-IPCountry": "TW"}, 303),  # allowed: on to the login redirect
    ({"CF-IPCountry": "JP"}, 303),
    ({"CF-IPCountry": "US"}, 403),
    ({}, 403),  # not via Cloudflare
])
def test_country_gate(gated_client, headers, status):
    response = gated_client.get("/", headers=headers, follow_redirects=False)
    assert response.status_code == status


def test_country_gate_leaves_healthz_and_api_rules(gated_client):
    assert gated_client.get("/healthz").status_code == 200
    assert gated_client.get("/api/v1/me").status_code == 403
    assert gated_client.get("/api/v1/me", headers={"CF-IPCountry": "TW"}).status_code == 401


def test_no_country_gate_by_default(client):
    assert client.get("/", follow_redirects=False).status_code == 303
