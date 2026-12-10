"""Kaggle submission attribution, content linking, DB sync and daily counts."""

from __future__ import annotations

import contextlib
import dataclasses
import os
from collections import Counter
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from g3 import data as g3_data
from kagglesdk.competitions.types.submission_status import SubmissionStatus

from hub import db, kaggle_sync
from hub.kaggle_sync import (
    KaggleClient,
    KaggleError,
    RawSubmission,
    attribute,
    sync_submissions,
    todays_counts,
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
    ("description", "submitted_by", "file_name", "member", "exp_id", "linked_by"),
    [
        # Rule 1: the member is whoever submitted; the prefix gives the exp-id.
        ("[alice][alice-001-base] msg", "bobk", "sub.csv", "bob", "alice-001-base", "prefix"),
        # The hub's own account is just a member's account now: no special prefix rule.
        ("[bob][bob-001-other] msg", HUB_USER, "sub.csv", "alice", "bob-001-other", "prefix"),
        ("plain", HUB_USER, "sub.csv", "alice", None, None),
        # Unknown user without prefix or ledger entry stays unattributed.
        ("plain", "stranger", "sub.csv", None, None, None),
        # Rule 3: ledger fallback by file name supplies exp-id and an unknown member.
        ("plain", "stranger", "old.csv", "alice", "alice-001-base", "ledger"),
        # Rule 3 keeps a member already known from the Kaggle username.
        ("plain", "bobk", "old.csv", "bob", "alice-001-base", "ledger"),
        # A prefix naming a non-member is ignored.
        ("[carol][carol-001-x] msg", "bobk", "sub.csv", "bob", None, None),
        # A valid prefix wins over the ledger's exp-id for the same file.
        ("[bob][bob-001-other] msg", "bobk", "old.csv", "bob", "bob-001-other", "prefix"),
        # Kaggle usernames compare case-insensitively.
        ("[bob][bob-001-other] msg", "BobK", "sub.csv", "bob", "bob-001-other", "prefix"),
        ("plain", "BOBK", "sub.csv", "bob", None, None),
    ],
)
def test_attribute_rules(registry, description, submitted_by, file_name, member, exp_id, linked_by):
    snapshot = registry.snapshot
    raw = _raw(description, submitted_by, file_name)

    row = attribute(raw, snapshot.team, snapshot.ledger)

    assert (row.member, row.exp_id, row.linked_by) == (member, exp_id, linked_by)
    assert row.kaggle_ref == raw.ref
    assert row.kaggle_user == submitted_by
    assert row.file_name == file_name
    assert row.description == description


# ------------------------------------------------------------------ DB sync


def test_sync_submissions_stores_attributed_rows(conn, registry, fake_kaggle):
    fake_kaggle.add("bobk", "[bob][bob-001-other] mine", "a.csv")
    fake_kaggle.add("bobk", "plain", "old.csv")

    count = sync_submissions(conn, fake_kaggle, registry.snapshot)

    assert count == 2
    rows = {r.file_name: r for r in db.list_submissions(conn)}
    assert (rows["a.csv"].member, rows["a.csv"].exp_id) == ("bob", "bob-001-other")
    assert (rows["old.csv"].member, rows["old.csv"].exp_id) == ("bob", "alice-001-base")
    assert db.get_meta(conn, "kaggle_synced_at") is not None
    assert db.get_meta(conn, "kaggle_sync_error") == ""


def test_sync_submissions_propagates_kaggle_errors(conn, registry, fake_kaggle):
    fake_kaggle.fail_with = KaggleError("network down")

    with pytest.raises(KaggleError):
        sync_submissions(conn, fake_kaggle, registry.snapshot)


# ------------------------------------------------------------------ content linking


def _csv_from(registry, exp_id: str, flip: int = 0) -> str:
    """The submission file a member would upload for exp_id, with `flip` labels changed."""
    labels = registry.test_logits(exp_id).argmax(axis=1)
    labels[:flip] = (labels[:flip] + 1) % 5
    rows = [f"{name},{label}" for name, label in zip(g3_data.test_filenames(), labels)]
    return "filename,label\n" + "\n".join(rows) + "\n"


def _synced(conn, registry, fake_kaggle) -> dict[int, db.SubmissionRow]:
    sync_submissions(conn, fake_kaggle, registry.snapshot)
    return {r.kaggle_ref: r for r in db.list_submissions(conn)}


def test_manual_upload_is_linked_by_its_labels(conn, registry, fake_kaggle):
    raw = fake_kaggle.add("stranger", "my best one", csv=_csv_from(registry, "bob-001-other", flip=3))

    row = _synced(conn, registry, fake_kaggle)[raw.ref]

    assert (row.exp_id, row.linked_by) == ("bob-001-other", "content")
    assert row.member == "bob"  # unknown Kaggle account: the experiment's owner
    assert row.agreement == pytest.approx(1 - 3 / g3_data.N_TEST)


def test_content_link_keeps_the_submitting_member(conn, registry, fake_kaggle):
    raw = fake_kaggle.add("bobk", "uploaded on the website", csv=_csv_from(registry, "alice-001-base"))
    row = _synced(conn, registry, fake_kaggle)[raw.ref]
    assert (row.member, row.exp_id, row.agreement) == ("bob", "alice-001-base", 1.0)


def test_prefix_with_an_unknown_experiment_is_checked_by_content(conn, registry, fake_kaggle):
    raw = fake_kaggle.add("bobk", "[bob][bob-001-typo] oops", csv=_csv_from(registry, "bob-001-other"))
    row = _synced(conn, registry, fake_kaggle)[raw.ref]
    assert (row.exp_id, row.linked_by) == ("bob-001-other", "content")


def test_no_link_when_no_bundle_agrees_closely(conn, registry, fake_kaggle):
    flip = int(g3_data.N_TEST * 0.01)  # 99% agreement: below the threshold
    raw = fake_kaggle.add("bobk", "something else", csv=_csv_from(registry, "bob-001-other", flip=flip))
    row = _synced(conn, registry, fake_kaggle)[raw.ref]
    assert (row.exp_id, row.linked_by) == (None, None)


def test_files_are_downloaded_once_and_rematched_from_cache(conn, registry, fake_kaggle):
    linked = fake_kaggle.add("bobk", "a", csv=_csv_from(registry, "bob-001-other"))
    broken = fake_kaggle.add("bobk", "b", csv="not a submission")
    fake_kaggle.add("bobk", "[bob][bob-001-other] has a prefix")
    fake_kaggle.add("bobk", "failed", status="ERROR")

    _synced(conn, registry, fake_kaggle)
    rows = _synced(conn, registry, fake_kaggle)

    assert sorted(fake_kaggle.downloads) == [linked.ref, broken.ref]
    assert rows[linked.ref].exp_id == "bob-001-other"  # still linked on the second sync
    assert rows[broken.ref].exp_id is None


def test_download_failure_is_retried_and_does_not_fail_the_sync(conn, registry, fake_kaggle):
    raw = fake_kaggle.add("bobk", "a", csv=_csv_from(registry, "bob-001-other"))
    fake_kaggle.download_fails_with = KaggleError("Kaggle API error 500")
    assert _synced(conn, registry, fake_kaggle)[raw.ref].exp_id is None

    fake_kaggle.download_fails_with = None
    assert _synced(conn, registry, fake_kaggle)[raw.ref].exp_id == "bob-001-other"
    assert fake_kaggle.downloads == [raw.ref, raw.ref]


def test_downloads_per_sync_are_capped(conn, registry, fake_kaggle, monkeypatch):
    monkeypatch.setattr(kaggle_sync, "MAX_DOWNLOADS_PER_SYNC", 2)
    for i in range(3):
        fake_kaggle.add("bobk", f"manual {i}", csv=_csv_from(registry, "bob-001-other"))
    _synced(conn, registry, fake_kaggle)
    assert len(fake_kaggle.downloads) == 2
    _synced(conn, registry, fake_kaggle)
    assert len(fake_kaggle.downloads) == 3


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
    api = SimpleNamespace(build_kaggle_client=lambda: contextlib.nullcontext(kaggle))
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


def test_download_submission_returns_the_csv_text(settings):
    requested: list[int] = []

    def download_submission(request):
        requested.append(request.submission_id)
        return SimpleNamespace(content=b"filename,label\nx.npy,3\n")

    kaggle = SimpleNamespace(competitions=SimpleNamespace(
        competition_api_client=SimpleNamespace(download_submission=download_submission)))
    client = KaggleClient(settings)
    client._api = SimpleNamespace(build_kaggle_client=lambda: contextlib.nullcontext(kaggle))

    assert client.download_submission(59623536) == "filename,label\nx.npy,3\n"
    assert requested == [59623536]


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
    row = attribute(raw, registry.snapshot.team, registry.snapshot.ledger)
    assert row.exp_id == exp_id
