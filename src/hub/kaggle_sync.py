r"""Kaggle: list the team's submissions, attribute them to members, and submit.

Public interface (implement exactly):

    @dataclass(frozen=True) RawSubmission
        ref: int; date: datetime (UTC); submitted_by: str (Kaggle username);
        description: str; file_name: str; status: str ("PENDING"/"COMPLETE"/"ERROR");
        public_score: float | None

    class KaggleClient                      the only class touching the `kaggle` package
        __init__(self, settings: Settings)  lazy: authenticate on first use. Sets
                                            os.environ KAGGLE_USERNAME / KAGGLE_KEY from settings
                                            before importing kaggle.api.kaggle_api_extended.KaggleApi
        list_submissions(self, competition) -> list[RawSubmission]
            ALL team submissions, following next_page_token: use
            `with api.build_kaggle_client() as k:` + kagglesdk ApiListSubmissionsRequest
            (competition_name, page_size=100, page_token) and
            k.competitions.competition_api_client.list_submissions(req); response has
            .submissions and .next_page_token. Username = submitted_by_ref or submitted_by.
            Naive datetimes are UTC. public_score "" / None -> None, else float.
        submit(self, competition, csv_path: Path, description) -> None
            api.competition_submit(str(csv_path), description, competition, quiet=True);
            raise KaggleError if the response message equals
            api.COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE.

    class KaggleError(Exception)

    PREFIX_RE = re.compile(r"^\[(?P<member>[a-z][a-z0-9]{1,15})\]\[(?P<exp_id>[a-z0-9-]+)\]")

    attribute(raw, team, ledger, hub_kaggle_user) -> db.SubmissionRow
        Rules in docs/ARCHITECTURE.md "Submission attribution". Kaggle usernames compare
        case-insensitively. A prefix member must exist in team.yaml to be used.

    sync_submissions(conn, client, snapshot, hub_kaggle_user) -> int
        client.list_submissions(snapshot.team.competition) -> attribute each ->
        db.upsert_submissions; db.set_meta("kaggle_synced_at", iso now) and
        db.set_meta("kaggle_sync_error", "") on success. Returns the number of rows.
        (Callers record failures in "kaggle_sync_error".)

    todays_counts(rows: Iterable[db.SubmissionRow], now: datetime) -> collections.Counter
        rows with submitted_at >= g3.quota.kaggle_day_start(now) and status != "ERROR",
        keyed by member (None for unattributed).

    write_submission_csv(path: Path, test_logits: numpy.ndarray) -> list[int]
        header "filename,label", rows in g3.data.test_filenames() order, label = argmax.
        Returns the label list.
"""

from __future__ import annotations

import csv
import os
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from g3.config import TeamConfig
from g3.data import N_CLASSES, test_filenames
from g3.ledger import LedgerEntry
from g3.quota import kaggle_day_start

from hub import db
from hub.config import Settings

PREFIX_RE = re.compile(r"^\[(?P<member>[a-z][a-z0-9]{1,15})\]\[(?P<exp_id>[a-z0-9-]+)\]")


class KaggleError(Exception):
    pass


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
        from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest

        raws: list[RawSubmission] = []
        page_token = ""
        with self._authenticated_api().build_kaggle_client() as kaggle:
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

    def submit(self, competition: str, csv_path: Path, description: str) -> None:
        api = self._authenticated_api()
        response = api.competition_submit(str(csv_path), description, competition, quiet=True)
        if response.message == api.COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE:
            raise KaggleError(f"Kaggle rejected the submission upload: {response.message}")

    def _authenticated_api(self) -> Any:
        # Imported here: the kaggle package authenticates on import and needs credentials.
        if self._api is None:
            s = self._settings
            # Only ever the hub's own account: without these settings the kaggle package would
            # silently fall back to whatever ~/.kaggle credentials exist on the machine.
            if not (s.kaggle_username and s.kaggle_key):
                raise KaggleError("Kaggle is not configured on the hub (HUB_KAGGLE_USERNAME / HUB_KAGGLE_KEY).")
            os.environ["KAGGLE_USERNAME"] = s.kaggle_username
            os.environ["KAGGLE_KEY"] = s.kaggle_key
            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.authenticate()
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


def attribute(
    raw: RawSubmission, team: TeamConfig, ledger: list[LedgerEntry], hub_kaggle_user: str
) -> db.SubmissionRow:
    """Decide which member and experiment a Kaggle submission belongs to."""
    prefix = PREFIX_RE.match(raw.description)
    prefix_member = prefix_exp = None
    if prefix and _is_team_member(team, prefix["member"]):
        prefix_member, prefix_exp = prefix["member"], prefix["exp_id"]

    if prefix_member and raw.submitted_by.lower() == hub_kaggle_user.lower():
        # The hub wrote this prefix itself when it submitted on a member's behalf.
        member, exp_id = prefix_member, prefix_exp
    else:
        known = team.member_by_kaggle(raw.submitted_by)
        member = known.name if known else None
        exp_id = prefix_exp

    if exp_id is None:
        entry = next((e for e in ledger if e.file_name == raw.file_name), None)
        if entry is not None:
            exp_id = entry.exp_id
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
    )


def sync_submissions(conn: sqlite3.Connection, client: KaggleClient, snapshot, hub_kaggle_user: str) -> int:
    raws = client.list_submissions(snapshot.team.competition)
    rows = [attribute(raw, snapshot.team, snapshot.ledger, hub_kaggle_user) for raw in raws]
    count = db.upsert_submissions(conn, rows)
    db.set_meta(conn, "kaggle_synced_at", db.to_iso(db.utcnow()))
    db.set_meta(conn, "kaggle_sync_error", "")
    return count


def todays_counts(rows: Iterable[db.SubmissionRow], now: datetime) -> Counter:
    start = kaggle_day_start(now)
    return Counter(r.member for r in rows if r.submitted_at >= start and r.status != "ERROR")


def write_submission_csv(path: Path, test_logits: np.ndarray) -> list[int]:
    names = test_filenames()
    if test_logits.shape != (len(names), N_CLASSES):
        raise ValueError(f"test logits have shape {test_logits.shape}, expected {(len(names), N_CLASSES)}")
    labels = [int(i) for i in test_logits.argmax(axis=1)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["filename", "label"])
        writer.writerows(zip(names, labels))
    return labels
