"""Kaggle submission attribution, DB sync, daily counts, and submission CSV."""

from __future__ import annotations

import contextlib
import dataclasses
import csv
import os
from collections import Counter
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from g3 import data as g3_data
from g3.data import N_TEST
from kagglesdk.competitions.types.submission_status import SubmissionStatus

from hub import db, kaggle_sync
from hub.config import Settings
from hub.kaggle_sync import (
    KaggleClient,
    KaggleError,
    RawSubmission,
    attribute,
    sync_submissions,
    todays_counts,
    write_submission_csv,
)

HUB_USER = "alicek"
NOON = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


def _raw(description: str = "plain", submitted_by: str = "bobk", file_name: str = "sub.csv") -> RawSubmission:
    return RawSubmission(
        ref=1,
        date=NOON,
        submitted_by=submitted_by,
        description=description,
        file_name=file_name,
        status="COMPLETE",
        public_score=None,
    )


def _row(member: str | None, submitted_at: datetime, status: str = "COMPLETE") -> db.SubmissionRow:
    return db.SubmissionRow(
        kaggle_ref=0,
        submitted_at=submitted_at,
        kaggle_user="x",
        member=member,
        exp_id=None,
        description="",
        file_name="sub.csv",
        status=status,
        public_score=None,
    )


# ------------------------------------------------------------------ attribution


@pytest.mark.parametrize(
    ("description", "submitted_by", "file_name", "member", "exp_id"),
    [
        # Rule 1: the hub account submitted on behalf of a member (prefix written by the hub).
        ("[bob][bob-001-other] msg", HUB_USER, "sub.csv", "bob", "bob-001-other"),
        # Rule 1 needs a valid prefix; without one the hub account maps to its member.
        ("plain", HUB_USER, "sub.csv", "alice", None),
        # Rule 2: a non-hub user is attributed by Kaggle username; the prefix gives the exp-id.
        ("[alice][alice-001-base] msg", "bobk", "sub.csv", "bob", "alice-001-base"),
        # Unknown user without prefix or ledger entry stays unattributed.
        ("plain", "stranger", "sub.csv", None, None),
        # Rule 3: ledger fallback by file name supplies exp-id and an unknown member.
        ("plain", "stranger", "old.csv", "alice", "alice-001-base"),
        # Rule 3 keeps a member already known from the Kaggle username.
        ("plain", "bobk", "old.csv", "bob", "alice-001-base"),
        # A prefix naming a non-member is ignored, for a member submitter ...
        ("[carol][carol-001-x] msg", "bobk", "sub.csv", "bob", None),
        # ... and for the hub account, which then falls back to its own member.
        ("[carol][carol-001-x] msg", HUB_USER, "sub.csv", "alice", None),
        # A valid prefix wins over the ledger's exp-id for the same file.
        ("[bob][bob-001-other] msg", "bobk", "old.csv", "bob", "bob-001-other"),
        # Kaggle usernames compare case-insensitively (hub account and members).
        ("[bob][bob-001-other] msg", "BobK", "sub.csv", "bob", "bob-001-other"),
        ("plain", "BOBK", "sub.csv", "bob", None),
        ("[bob][bob-001-other] msg", "ALICEK", "sub.csv", "bob", "bob-001-other"),
    ],
)
def test_attribute_rules(registry, description, submitted_by, file_name, member, exp_id):
    snapshot = registry.snapshot
    raw = _raw(description, submitted_by, file_name)

    row = attribute(raw, snapshot.team, snapshot.ledger, HUB_USER)

    assert (row.member, row.exp_id) == (member, exp_id)
    assert row.kaggle_ref == raw.ref
    assert row.kaggle_user == submitted_by
    assert row.file_name == file_name
    assert row.description == description


# ------------------------------------------------------------------ DB sync


def test_sync_submissions_stores_attributed_rows(conn, registry, fake_kaggle, settings):
    fake_kaggle.add(HUB_USER, "[bob][bob-001-other] for bob", "a.csv")
    fake_kaggle.add("bobk", "plain", "old.csv")

    count = sync_submissions(conn, fake_kaggle, registry.snapshot, settings.kaggle_username)

    assert count == 2
    rows = {r.file_name: r for r in db.list_submissions(conn)}
    assert (rows["a.csv"].member, rows["a.csv"].exp_id) == ("bob", "bob-001-other")
    assert (rows["old.csv"].member, rows["old.csv"].exp_id) == ("bob", "alice-001-base")
    assert db.get_meta(conn, "kaggle_synced_at") is not None
    assert db.get_meta(conn, "kaggle_sync_error") == ""


def test_sync_submissions_propagates_kaggle_errors(conn, registry, fake_kaggle, settings):
    fake_kaggle.fail_with = KaggleError("network down")

    with pytest.raises(KaggleError):
        sync_submissions(conn, fake_kaggle, registry.snapshot, settings.kaggle_username)


# ------------------------------------------------------------------ daily counts


def test_todays_counts_excludes_yesterday_and_errors():
    rows = [
        _row("alice", datetime(2026, 12, 10, 1, 0, tzinfo=timezone.utc)),
        _row("bob", datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc), status="PENDING"),
        _row("alice", datetime(2026, 12, 9, 23, 59, tzinfo=timezone.utc)),
        _row("alice", datetime(2026, 12, 10, 3, 0, tzinfo=timezone.utc), status="ERROR"),
        _row(None, datetime(2026, 12, 10, 5, 0, tzinfo=timezone.utc)),
    ]

    counts = todays_counts(rows, NOON)

    assert counts == Counter({"alice": 1, "bob": 1, None: 1})


# ------------------------------------------------------------------ submission CSV


def test_write_submission_csv_follows_test_order(fake_registry, tmp_path):
    logits = np.zeros((N_TEST, 5), dtype=np.float32)
    expected = [i % 5 for i in range(N_TEST)]
    logits[np.arange(N_TEST), expected] = 1.0
    path = tmp_path / "sub.csv"

    labels = write_submission_csv(path, logits)

    assert labels == expected
    with open(path, newline="", encoding="utf-8") as f:
        reader = list(csv.reader(f))
    assert reader[0] == ["filename", "label"]
    assert len(reader) == N_TEST + 1
    assert [row[0] for row in reader[1:]] == list(g3_data.test_filenames())
    assert [int(row[1]) for row in reader[1:]] == expected


def test_write_submission_csv_rejects_wrong_shape(fake_registry, tmp_path):
    with pytest.raises(ValueError):
        write_submission_csv(tmp_path / "sub.csv", np.zeros((3, 5), dtype=np.float32))


# ------------------------------------------------------------------ KaggleClient


def test_client_construction_has_no_side_effects(settings, monkeypatch):
    """Credentials are exported only when the hub actually talks to Kaggle."""
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    KaggleClient(settings.model_copy(update={"kaggle_username": "hubuser", "kaggle_key": "hubkey"}))
    assert "KAGGLE_USERNAME" not in os.environ
    assert "KAGGLE_KEY" not in os.environ


class _StubCompetitionApi:
    """Serves pages keyed by request page_token, like the Kaggle competition API."""

    def __init__(self, pages: dict[str, SimpleNamespace]) -> None:
        self.pages = pages
        self.requests: list[SimpleNamespace] = []

    def list_submissions(self, request):
        self.requests.append(SimpleNamespace(
            competition=request.competition_name,
            page_token=request.page_token,
            page_size=request.page_size,
        ))
        return self.pages[request.page_token]


def _stub_kaggle_api(pages: dict[str, SimpleNamespace]) -> tuple[SimpleNamespace, _StubCompetitionApi]:
    competition_api = _StubCompetitionApi(pages)
    kaggle = SimpleNamespace(competitions=SimpleNamespace(competition_api_client=competition_api))
    api = SimpleNamespace(
        build_kaggle_client=lambda: contextlib.nullcontext(kaggle),
        COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE="Could not submit to competition",
    )
    return api, competition_api


def _api_submission(**fields) -> SimpleNamespace:
    base = {
        "ref": 1, "date": datetime(2026, 12, 10, 8, 30), "submitted_by": "bobk",
        "submitted_by_ref": None, "description": "d", "file_name": "f.csv",
        "status": SubmissionStatus.COMPLETE, "public_score": "0.61",
    }
    return SimpleNamespace(**(base | fields))


def test_list_submissions_follows_pages_and_converts(settings):
    pages = {
        "": SimpleNamespace(
            submissions=[_api_submission(ref=1)], next_page_token="page2"
        ),
        "page2": SimpleNamespace(
            submissions=[_api_submission(
                ref=2, submitted_by="ignored", submitted_by_ref="alicek",
                status=SubmissionStatus.ERROR, public_score="", date=datetime(2026, 12, 10, 9, 0),
            )],
            next_page_token="",
        ),
    }
    api, competition_api = _stub_kaggle_api(pages)
    client = KaggleClient(settings)
    client._api = api

    raws = client.list_submissions("the-competition")

    assert [r.ref for r in raws] == [1, 2]
    assert [(q.competition, q.page_token, q.page_size) for q in competition_api.requests] == [
        ("the-competition", "", 100),
        ("the-competition", "page2", 100),
    ]
    first, second = raws
    assert first.submitted_by == "bobk"
    assert first.public_score == pytest.approx(0.61)
    assert first.date == datetime(2026, 12, 10, 8, 30, tzinfo=timezone.utc)
    assert second.submitted_by == "alicek"
    assert second.status == "ERROR"
    assert second.public_score is None


def test_submit_sends_description_and_raises_on_upload_failure(settings, tmp_path):
    csv_path = tmp_path / "sub.csv"
    csv_path.write_text("filename,label\n")
    calls: list[tuple] = []
    outcome = {"message": "ok"}

    def competition_submit(file_name, message, competition, quiet):
        calls.append((file_name, message, competition, quiet))
        return SimpleNamespace(message=outcome["message"])

    api = SimpleNamespace(
        competition_submit=competition_submit,
        COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE="Could not submit to competition",
    )
    client = KaggleClient(settings)
    client._api = api

    client.submit("the-competition", csv_path, "[alice][alice-001-base] hi")
    assert calls == [(str(csv_path), "[alice][alice-001-base] hi", "the-competition", True)]

    outcome["message"] = "Could not submit to competition"
    with pytest.raises(KaggleError):
        client.submit("the-competition", csv_path, "again")


def test_client_refuses_without_hub_credentials(settings):
    """Never fall back to the machine's own ~/.kaggle credentials."""
    client = KaggleClient(settings.model_copy(update={"kaggle_key": ""}))
    with pytest.raises(KaggleError, match="not configured"):
        client.list_submissions("2026-DL-Final-Project")


@pytest.mark.parametrize(("key", "expected"), [
    ("0123456789abcdef0123456789abcdef", {"KAGGLE_USERNAME": "hubuser", "KAGGLE_KEY": "0123456789abcdef0123456789abcdef"}),
    ("KGAT_abc123", {"KAGGLE_API_TOKEN": "KGAT_abc123"}),
])
def test_credentials_env_handles_legacy_key_and_api_token(key, expected):
    assert kaggle_sync.kaggle_credentials_env("hubuser", key) == expected


@pytest.mark.parametrize(("status", "fragment"), [
    (401, "rejected the hub's credentials"),
    (403, "accepted its rules"),
    (500, "Kaggle API error 500"),
])
def test_http_errors_become_readable_kaggle_errors(settings, status, fragment):
    class HTTPError(Exception):
        response = SimpleNamespace(status_code=status)

    def fail(request):
        raise HTTPError("boom")

    kaggle = SimpleNamespace(competitions=SimpleNamespace(
        competition_api_client=SimpleNamespace(list_submissions=fail)))
    client = KaggleClient(settings)
    client._api = SimpleNamespace(build_kaggle_client=lambda: contextlib.nullcontext(kaggle))
    with pytest.raises(KaggleError, match=fragment):
        client.list_submissions("c")


@pytest.mark.parametrize(("file_name", "description", "exp_id"), [
    ("submission.csv", "plain", "bob-001-other"),  # a generic file name: the Kaggle id decides
    ("old.csv", "plain", "bob-001-other"),  # the exact id wins over a file-name entry
    ("submission.csv", "[alice][alice-001-base] m", "alice-001-base"),  # a prefix still wins
])
def test_attribute_matches_ledger_by_kaggle_ref(registry, file_name, description, exp_id):
    raw = dataclasses.replace(_raw(description, "stranger", file_name), ref=777)
    row = attribute(raw, registry.snapshot.team, registry.snapshot.ledger, HUB_USER)
    assert row.exp_id == exp_id
