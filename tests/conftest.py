"""Shared fixtures.

Tests need the g3 package and the registry's `common/` data: install the registry with
`pip install -e <registry>` and point G3_TEST_REGISTRY at it (default: the sibling folder
../deep-learning-final-group-3).

Fake team: alice (admin, GitHub alice-gh, Kaggle alicek = the hub's Kaggle account) and
bob (GitHub bob-gh, Kaggle bobk). Bundles: alice-001-base (model, 1000 params, weights.json),
bob-001-other (model, 2000 params, no weights), alice-002-ens (ensemble of both, 3000 params).
Ledger: "old.csv" -> alice-001-base, public score 0.61.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from tests.fakes import FakeKaggle, FakeStorage

HUB_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_SOURCE = Path(
    os.environ.get("G3_TEST_REGISTRY", HUB_ROOT.parent / "deep-learning-final-group-3")
).resolve()
HUB_KAGGLE_USER = "alicek"


def _clear_g3_caches() -> None:
    from g3 import config, data

    config.load_team.cache_clear()
    data.load_folds.cache_clear()
    data.test_filenames.cache_clear()


def _write_bundle(root: Path, exp_id: str, *, kind: str, params: int, seed: int,
                  components: list[dict] | None = None, weights: bool = False) -> None:
    from g3 import bundle as B
    from g3.data import N_TEST, N_TRAIN, load_folds

    owner = exp_id.split("-")[0]
    path = root / "results" / owner / exp_id
    (path / "code").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    np.save(path / "oof_logits.npy", rng.normal(size=(N_TRAIN, 5)).astype(np.float32))
    np.save(path / "test_logits.npy", rng.normal(size=(N_TEST, 5)).astype(np.float32))
    (path / "code" / "train.py").write_text("print('train')\n")
    record = {
        "id": exp_id, "owner": owner, "title": f"title of {exp_id}", "kind": kind,
        "date": "2026-12-11", "hypothesis": "h", "verdict": "neutral",
        "conclusion": f"conclusion of {exp_id}", "params": params, "inference": "i",
        "reproduce": "python code/train.py" if kind == "model" else None,
        "tags": ["test", kind], "components": components or [],
    }
    (path / "record.yaml").write_text(yaml.safe_dump(record))
    B.write_json(path, "cv.json", B.compute_cv(path, load_folds()))
    if weights:
        entry = {"name": "model_u1.pt", "sha256": "a" * 64, "bytes": 123,
                 "key": f"weights/{owner}/{exp_id}/{'a' * 64}/model_u1.pt"}
        (path / "weights.json").write_text(json.dumps({"files": [entry]}))


@pytest.fixture
def fake_registry(tmp_path, monkeypatch) -> Path:
    if not (REGISTRY_SOURCE / "common" / "folds.csv").exists():
        pytest.skip(f"registry not found at {REGISTRY_SOURCE}; set G3_TEST_REGISTRY")
    root = tmp_path / "registry"
    shutil.copytree(REGISTRY_SOURCE / "common", root / "common")
    team = yaml.safe_load((REGISTRY_SOURCE / "team.yaml").read_text())
    team["team_id"] = "3"
    team["admins"] = ["alice"]
    team["members"] = [
        {"name": "alice", "github": "alice-gh", "kaggle": HUB_KAGGLE_USER},
        {"name": "bob", "github": "bob-gh", "kaggle": "bobk"},
    ]
    (root / "team.yaml").write_text(yaml.safe_dump(team))
    (root / "ledger").mkdir()
    (root / "ledger" / "pre_registry_submissions.yaml").write_text(yaml.safe_dump([
        {"file_name": "old.csv", "member": "alice", "exp_id": "alice-001-base", "public_score": 0.61},
        {"kaggle_ref": 777, "member": "bob", "exp_id": "bob-001-other", "public_score": 0.55},
    ]))
    monkeypatch.setenv("G3_REPO", str(root))
    _clear_g3_caches()
    _write_bundle(root, "alice-001-base", kind="model", params=1000, seed=1, weights=True)
    _write_bundle(root, "bob-001-other", kind="model", params=2000, seed=2)
    _write_bundle(root, "alice-002-ens", kind="ensemble", params=3000, seed=3, components=[
        {"id": "alice-001-base", "weight": 0.5}, {"id": "bob-001-other", "weight": 0.5}])
    yield root
    _clear_g3_caches()


@pytest.fixture
def settings(tmp_path, fake_registry):
    from hub.config import Settings

    return Settings(
        session_secret="test-secret",
        base_url="http://testserver",
        database_path=tmp_path / "hub.sqlite3",
        registry_dir=fake_registry,
        kaggle_username=HUB_KAGGLE_USER,
        background_tasks=False,
        dev_login=True,
        github_client_id="gh-client",
        github_client_secret="gh-secret",
    )


@pytest.fixture
def conn(settings):
    from hub import db

    connection = db.connect(settings.database_path)
    db.init_db(connection)
    yield connection
    connection.close()


@pytest.fixture
def fake_storage() -> FakeStorage:
    return FakeStorage()


@pytest.fixture
def fake_kaggle() -> FakeKaggle:
    return FakeKaggle(HUB_KAGGLE_USER)


@pytest.fixture
def registry(settings):
    from hub.registry import Registry

    reg = Registry(settings)
    reg.load()
    return reg


@pytest.fixture
def client(settings, registry, fake_storage, fake_kaggle):
    from hub.main import create_app

    app = create_app(settings, registry=registry, storage=fake_storage, kaggle=fake_kaggle)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def alice_token(conn) -> str:
    from hub import auth

    return auth.issue_token(conn, "alice")


@pytest.fixture
def bob_token(conn) -> str:
    from hub import auth

    return auth.issue_token(conn, "bob")


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}
