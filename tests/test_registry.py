"""Registry snapshot loading, validation, and git sync against a local repository."""

from __future__ import annotations

import base64
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from g3.data import N_TEST

from hub.registry import Registry, RegistryError

TOKEN = "github_pat_SECRETVALUE0123456789"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _commit_all(repo: Path, message: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false",
         "commit", "-m", message)


def test_load_builds_snapshot(registry):
    snapshot = registry.snapshot

    assert set(snapshot.experiments) == {"alice-001-base", "bob-001-other", "alice-002-ens"}
    base = snapshot.experiments["alice-001-base"]
    assert base.record.owner == "alice"
    assert base.cv is not None and "macro_f1" in base.cv
    assert base.weights is not None and base.weights["files"][0]["name"] == "model_u1.pt"
    assert snapshot.experiments["bob-001-other"].weights is None
    assert snapshot.team.competition
    assert [e.exp_id for e in snapshot.ledger] == ["alice-001-base", "bob-001-other"]
    assert snapshot.commit == ""  # the fixture registry is not a git repository


def test_snapshot_before_load_raises(settings):
    with pytest.raises(RuntimeError):
        _ = Registry(settings).snapshot


def test_test_logits_shape_and_dtype(registry):
    logits = registry.test_logits("alice-001-base")

    assert logits.shape == (N_TEST, 5)
    assert logits.dtype.name == "float32"


def test_validate_accepts_fixture_bundles(registry):
    assert registry.validate("alice-001-base").ok
    assert registry.validate("alice-002-ens").ok


def test_validate_warns_when_weights_missing(registry):
    report = registry.validate("bob-001-other")

    assert report.ok
    assert any("weights.json" in w for w in report.warnings)


def test_sync_clones_then_updates(settings, fake_registry, tmp_path):
    source = tmp_path / "source"
    shutil.copytree(fake_registry, source)
    _git(source, "init", "-b", "main")
    _commit_all(source, "initial")
    synced = settings.model_copy(update={
        "registry_url": str(source),
        "registry_dir": tmp_path / "clone",
        "registry_branch": "main",
    })
    registry = Registry(synced)

    assert registry.sync() is True
    assert "alice-001-base" in registry.snapshot.experiments
    assert "alice-003-copy" not in registry.snapshot.experiments
    first_commit = registry.snapshot.commit
    assert first_commit

    assert registry.sync() is False
    assert registry.snapshot.commit == first_commit

    new_bundle = source / "results" / "alice" / "alice-003-copy"
    shutil.copytree(source / "results" / "alice" / "alice-001-base", new_bundle)
    record = yaml.safe_load((new_bundle / "record.yaml").read_text())
    record["id"] = "alice-003-copy"
    (new_bundle / "record.yaml").write_text(yaml.safe_dump(record))
    _commit_all(source, "add alice-003-copy")

    assert registry.sync() is True
    assert registry.snapshot.commit != first_commit
    assert "alice-003-copy" in registry.snapshot.experiments


def test_token_is_not_written_to_clone_config(settings, fake_registry, tmp_path):
    source = tmp_path / "source"
    shutil.copytree(fake_registry, source)
    _git(source, "init", "-b", "main")
    _commit_all(source, "initial")
    clone_dir = tmp_path / "clone"
    synced = settings.model_copy(update={
        "registry_url": str(source),
        "registry_dir": clone_dir,
        "registry_token": TOKEN,
    })

    assert Registry(synced).sync() is True
    assert TOKEN not in (clone_dir / ".git" / "config").read_text()


def test_sync_error_hides_token(settings, tmp_path):
    missing = tmp_path / "does-not-exist"
    failing = settings.model_copy(update={
        "registry_url": str(missing),
        "registry_dir": tmp_path / "clone",
        "registry_token": TOKEN,
    })
    basic = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()

    with pytest.raises(RegistryError) as info:
        Registry(failing).sync()

    message = str(info.value)
    assert "git clone failed" in message
    assert TOKEN not in message
    assert basic not in message
