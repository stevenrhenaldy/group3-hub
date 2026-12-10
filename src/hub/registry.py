"""The hub's clone of the results registry and an immutable snapshot of its contents.

Public interface (implement exactly):

    @dataclass(frozen=True) Experiment
        record: g3.bundle.Record
        cv: dict | None              parsed cv.json
        weights: dict | None         parsed weights.json
        path: Path                   bundle folder

    @dataclass(frozen=True) Snapshot
        commit: str                  git HEAD sha ("" when loaded from a non-git folder)
        team: g3.config.TeamConfig
        experiments: dict[str, Experiment]    only bundles whose record.yaml parses
        ledger: list[g3.ledger.LedgerEntry]
        loaded_at: datetime (UTC)

    class Registry
        __init__(self, settings: Settings)
        sync(self) -> bool
            If settings.registry_dir has no .git: `git clone --branch <registry_branch>
            <settings.clone_url> <registry_dir>`; else `git fetch origin <branch>` then
            `git reset --hard origin/<branch>`. When settings.registry_token is set, pass it
            ONLY via `git -c http.extraHeader="Authorization: Basic <b64('x-access-token:'+token)>"`
            (never in the URL / .git/config). Raises RegistryError (with git's stderr, token
            redacted) on failure. Then reloads the snapshot if HEAD changed (or none loaded yet).
            Returns True if the snapshot was (re)loaded.
        load(self) -> Snapshot
            Build a snapshot from registry_dir without git operations (used by sync and tests):
            set os.environ["G3_REPO"] = str(registry_dir), clear g3 caches
            (g3.config.load_team, g3.data.load_folds, g3.data.test_filenames), then read team,
            every results/*/*/record.yaml (+ cv.json / weights.json), and the ledger.
            Stores it as the current snapshot and returns it.
        snapshot (property) -> Snapshot     RuntimeError if nothing loaded yet
        test_logits(self, exp_id) -> numpy.ndarray   (N_TEST, 5) float32 from the snapshot path
        validate(self, exp_id) -> g3.bundle.Report   g3.bundle.validate_bundle against the
                                                     current snapshot (known = all records)

    class RegistryError(Exception)

Thread safety: the snapshot reference is swapped atomically under a threading.Lock; readers
just take `registry.snapshot` once per request and use that object.
"""

from __future__ import annotations

import base64
import os
import subprocess
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import g3.bundle
import g3.config
import g3.data
import g3.ledger
import numpy as np
from g3.bundle import Record, Report
from g3.config import TeamConfig
from g3.ledger import LedgerEntry

from hub.config import Settings


class RegistryError(Exception):
    pass


@dataclass(frozen=True)
class Experiment:
    record: Record
    cv: dict | None
    weights: dict | None
    path: Path


@dataclass(frozen=True)
class Snapshot:
    commit: str
    team: TeamConfig
    experiments: dict[str, Experiment]
    ledger: list[LedgerEntry]
    loaded_at: datetime


class Registry:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._snapshot: Snapshot | None = None
        self._lock = threading.Lock()  # guards the snapshot reference
        self._sync_lock = threading.Lock()  # one git operation on the clone at a time

    def sync(self) -> bool:
        """Clone or update the registry, then reload the snapshot if HEAD moved."""
        registry_dir = self._settings.registry_dir
        branch = self._settings.registry_branch
        with self._sync_lock:
            if (registry_dir / ".git").exists():
                self._git(["fetch", "origin", branch], cwd=registry_dir)
                self._git(["reset", "--hard", f"origin/{branch}"], cwd=registry_dir)
            else:
                registry_dir.parent.mkdir(parents=True, exist_ok=True)
                self._git(
                    ["clone", "--branch", branch, self._settings.clone_url, str(registry_dir)],
                    cwd=registry_dir.parent,
                )
            head = self._commit(registry_dir)
            with self._lock:
                current = self._snapshot
            if current is not None and current.commit == head:
                return False
            self.load()
            return True

    def load(self) -> Snapshot:
        """Read the registry folder (no git) into a new snapshot and make it current."""
        registry_dir = self._settings.registry_dir
        os.environ["G3_REPO"] = str(registry_dir)
        g3.config.load_team.cache_clear()
        g3.data.load_folds.cache_clear()
        g3.data.test_filenames.cache_clear()

        team = g3.config.load_team()
        records, _broken = g3.bundle.load_registry()
        experiments: dict[str, Experiment] = {}
        for bundle_path in g3.bundle.iter_bundles():
            record = records.get(bundle_path.name)
            if record is None:
                continue
            experiments[bundle_path.name] = Experiment(
                record=record,
                cv=g3.bundle.load_json(bundle_path, "cv.json"),
                weights=g3.bundle.load_json(bundle_path, "weights.json"),
                path=bundle_path,
            )
        snapshot = Snapshot(
            commit=self._commit(registry_dir),
            team=team,
            experiments=experiments,
            ledger=g3.ledger.load_entries(),
            loaded_at=datetime.now(timezone.utc),
        )
        with self._lock:
            self._snapshot = snapshot
        return snapshot

    @property
    def snapshot(self) -> Snapshot:
        with self._lock:
            snapshot = self._snapshot
        if snapshot is None:
            raise RuntimeError("registry snapshot not loaded; call sync() or load() first")
        return snapshot

    def test_logits(self, exp_id: str) -> np.ndarray:
        path = self.snapshot.experiments[exp_id].path / "test_logits.npy"
        return np.load(path, allow_pickle=False).astype(np.float32)

    def validate(self, exp_id: str) -> Report:
        snapshot = self.snapshot
        known = {eid: exp.record for eid, exp in snapshot.experiments.items()}
        return g3.bundle.validate_bundle(
            snapshot.experiments[exp_id].path, snapshot.team, g3.data.load_folds(), known
        )

    # ----------------------------------------------------------------- git helpers

    def _git(self, args: list[str], *, cwd: Path) -> str:
        """Run git and return its stripped stdout; errors are raised without the token."""
        cmd = ["git", *self._auth_args(), *args]
        result = subprocess.run(cmd, check=False, capture_output=True, text=True, cwd=cwd)
        if result.returncode != 0:
            raise RegistryError(self._redact(f"git {args[0]} failed: {result.stderr.strip()}"))
        return result.stdout.strip()

    def _commit(self, registry_dir: Path) -> str:
        if not (registry_dir / ".git").exists():
            return ""
        return self._git(["rev-parse", "HEAD"], cwd=registry_dir)

    def _basic_credentials(self) -> str:
        raw = f"x-access-token:{self._settings.registry_token}".encode()
        return base64.b64encode(raw).decode("ascii")

    def _auth_args(self) -> list[str]:
        if not self._settings.registry_token:
            return []
        return ["-c", f"http.extraHeader=Authorization: Basic {self._basic_credentials()}"]

    def _redact(self, text: str) -> str:
        token = self._settings.registry_token
        if not token:
            return text
        return text.replace(token, "***").replace(self._basic_credentials(), "***")
