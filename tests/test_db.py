from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

from hub import db
from hub.db import SubmissionRow, WeightRow

T0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)


def _submission(ref: int, **overrides) -> SubmissionRow:
    fields = dict(
        kaggle_ref=ref,
        submitted_at=T0 + timedelta(hours=ref),
        kaggle_user="alicek",
        member="alice",
        exp_id="alice-001-base",
        description=f"[alice][alice-001-base] run {ref}",
        file_name=f"sub_{ref}.csv",
        status="COMPLETE",
        public_score=0.5,
    )
    fields.update(overrides)
    return SubmissionRow(**fields)


def _weight(key: str, name: str, exp_id: str = "alice-001-base") -> WeightRow:
    return WeightRow(
        key=key,
        exp_id=exp_id,
        member="alice",
        name=name,
        sha256="a" * 64,
        bytes=123,
        uploaded_at=T0,
    )


def test_init_db_is_idempotent(conn):
    db.init_db(conn)
    db.init_db(conn)
    tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"api_tokens", "submissions", "weight_uploads", "meta"} <= tables


def test_connect_creates_parent_dir_and_sets_pragmas(tmp_path):
    connection = db.connect(tmp_path / "nested" / "dir" / "hub.sqlite3")
    try:
        assert (tmp_path / "nested" / "dir").is_dir()
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.row_factory is sqlite3.Row
    finally:
        connection.close()


def test_token_issue_resolve_and_list(conn):
    token_id = db.insert_token(conn, "alice", "hash-1", "g3_abcdef")

    assert db.member_for_token_hash(conn, "hash-1") == "alice"
    assert db.member_for_token_hash(conn, "unknown") is None

    tokens = db.list_tokens(conn, "alice")
    assert [t.id for t in tokens] == [token_id]
    assert tokens[0].prefix == "g3_abcdef"
    assert tokens[0].created_at.tzinfo is not None
    assert tokens[0].last_used_at is not None
    assert tokens[0].revoked_at is None


def test_member_for_token_hash_sets_last_used_at(conn):
    db.insert_token(conn, "alice", "hash-1", "g3_abcdef")
    assert db.list_tokens(conn, "alice")[0].last_used_at is None

    db.member_for_token_hash(conn, "hash-1")

    assert db.list_tokens(conn, "alice")[0].last_used_at is not None


def test_revoke_token_blocks_resolution_and_keeps_listing(conn):
    token_id = db.insert_token(conn, "alice", "hash-1", "g3_abcdef")

    assert db.revoke_token(conn, "alice", token_id) is True

    assert db.member_for_token_hash(conn, "hash-1") is None
    tokens = db.list_tokens(conn, "alice")
    assert len(tokens) == 1
    assert tokens[0].revoked_at is not None


def test_revoke_token_keeps_original_revocation_time(conn):
    token_id = db.insert_token(conn, "alice", "hash-1", "g3_abcdef")
    db.revoke_token(conn, "alice", token_id)
    first_revoked_at = db.list_tokens(conn, "alice")[0].revoked_at

    db.revoke_token(conn, "alice", token_id)

    assert db.list_tokens(conn, "alice")[0].revoked_at == first_revoked_at


def test_other_member_cannot_revoke_token(conn):
    token_id = db.insert_token(conn, "alice", "hash-1", "g3_abcdef")

    assert db.revoke_token(conn, "bob", token_id) is False

    assert db.member_for_token_hash(conn, "hash-1") == "alice"


def test_revoke_unknown_token_returns_false(conn):
    assert db.revoke_token(conn, "alice", 999) is False


def test_list_tokens_is_newest_first_and_scoped_to_member(conn):
    first = db.insert_token(conn, "alice", "hash-1", "g3_aaaaaaa")
    second = db.insert_token(conn, "alice", "hash-2", "g3_bbbbbbb")
    db.insert_token(conn, "bob", "hash-3", "g3_ccccccc")

    assert [t.id for t in db.list_tokens(conn, "alice")] == [second, first]


def test_upsert_submissions_inserts_then_updates(conn):
    assert db.upsert_submissions(conn, [_submission(1), _submission(2)]) == 2

    updated = _submission(1, status="ERROR", public_score=0.9, member=None, exp_id=None)
    assert db.upsert_submissions(conn, [updated]) == 1

    rows = {row.kaggle_ref: row for row in db.list_submissions(conn)}
    assert len(rows) == 2
    assert rows[1].status == "ERROR"
    assert rows[1].public_score == 0.9
    assert rows[1].member is None
    assert rows[1].exp_id is None
    assert rows[2].status == "COMPLETE"


def test_upsert_round_trips_timestamps(conn):
    db.upsert_submissions(conn, [_submission(1)])

    [row] = db.list_submissions(conn)

    assert row.submitted_at == T0 + timedelta(hours=1)
    assert row.submitted_at.tzinfo is not None


def test_list_submissions_orders_newest_first(conn):
    db.upsert_submissions(conn, [_submission(1), _submission(3), _submission(2)])

    assert [r.kaggle_ref for r in db.list_submissions(conn)] == [3, 2, 1]


def test_list_submissions_limit(conn):
    db.upsert_submissions(conn, [_submission(1), _submission(2), _submission(3)])

    assert [r.kaggle_ref for r in db.list_submissions(conn, limit=2)] == [3, 2]


def test_list_submissions_filters_by_member_and_exp_id(conn):
    db.upsert_submissions(conn, [
        _submission(1, member="alice", exp_id="alice-001-base"),
        _submission(2, member="bob", exp_id="alice-001-base"),
        _submission(3, member="alice", exp_id="alice-002-ens"),
    ])

    assert [r.kaggle_ref for r in db.list_submissions(conn, member="alice")] == [3, 1]
    assert [r.kaggle_ref for r in db.list_submissions(conn, exp_id="alice-001-base")] == [2, 1]
    assert [
        r.kaggle_ref for r in db.list_submissions(conn, member="alice", exp_id="alice-001-base")
    ] == [1]


def test_list_submissions_since_is_inclusive(conn):
    db.upsert_submissions(conn, [_submission(1), _submission(2), _submission(3)])

    since = T0 + timedelta(hours=2)

    assert [r.kaggle_ref for r in db.list_submissions(conn, since=since)] == [3, 2]


def test_best_public_scores_takes_max_and_ignores_nulls(conn):
    db.upsert_submissions(conn, [
        _submission(1, exp_id="alice-001-base", public_score=0.61),
        _submission(2, exp_id="alice-001-base", public_score=0.70),
        _submission(3, exp_id="alice-001-base", public_score=None),
        _submission(4, exp_id="bob-001-other", public_score=0.4),
        _submission(5, exp_id=None, public_score=0.99),
    ])

    assert db.best_public_scores(conn) == {"alice-001-base": 0.70, "bob-001-other": 0.4}


def test_best_public_scores_empty(conn):
    assert db.best_public_scores(conn) == {}


def test_record_weight_ignores_duplicate_key(conn):
    db.record_weight(conn, _weight("k1", "model_u1.pt"))
    db.record_weight(conn, _weight("k1", "other.pt"))

    weights = db.list_weights(conn, "alice-001-base")
    assert len(weights) == 1
    assert weights[0].name == "model_u1.pt"
    assert weights[0].uploaded_at == T0


def test_list_weights_filters_by_exp_id_and_orders_by_name(conn):
    db.record_weight(conn, _weight("k2", "b.pt"))
    db.record_weight(conn, _weight("k1", "a.pt"))
    db.record_weight(conn, _weight("k3", "c.pt", exp_id="bob-001-other"))

    assert [w.name for w in db.list_weights(conn, "alice-001-base")] == ["a.pt", "b.pt"]
    assert db.list_weights(conn, "missing") == []


def test_meta_set_get_and_overwrite(conn):
    assert db.get_meta(conn, "registry_commit") is None

    db.set_meta(conn, "registry_commit", "abc")
    assert db.get_meta(conn, "registry_commit") == "abc"

    db.set_meta(conn, "registry_commit", "def")
    assert db.get_meta(conn, "registry_commit") == "def"


def test_init_db_adds_link_columns_to_an_old_database(tmp_path):
    old = db.connect(tmp_path / "old.sqlite3")
    old.executescript("""
        CREATE TABLE submissions (kaggle_ref INTEGER PRIMARY KEY, submitted_at TEXT NOT NULL,
            kaggle_user TEXT NOT NULL, member TEXT, exp_id TEXT, description TEXT NOT NULL,
            file_name TEXT NOT NULL, status TEXT NOT NULL, public_score REAL);
        INSERT INTO submissions VALUES (1, '2026-12-10T00:00:00+00:00', 'k', 'bob', NULL, 'd', 'f', 'COMPLETE', 0.7);
    """)
    db.init_db(old)
    db.init_db(old)  # idempotent

    [row] = db.list_submissions(old)
    assert (row.public_score, row.linked_by, row.agreement) == (0.7, None, None)
    db.record_submission_file(old, 1, "0123", None)
    db.record_submission_file(old, 2, None, "not a submission")
    assert db.submission_files(old) == {1: "0123", 2: None}


def test_tokens_keep_an_optional_label_and_old_databases_gain_the_column(tmp_path):
    old = db.connect(tmp_path / "old.sqlite3")
    old.executescript("""
        CREATE TABLE api_tokens (id INTEGER PRIMARY KEY AUTOINCREMENT, member TEXT NOT NULL,
            token_hash TEXT NOT NULL UNIQUE, prefix TEXT NOT NULL, created_at TEXT NOT NULL,
            last_used_at TEXT, revoked_at TEXT);
        INSERT INTO api_tokens (member, token_hash, prefix, created_at)
            VALUES ('alice', 'h1', 'g3_aaaaaaa', '2026-12-10T00:00:00+00:00');
    """)
    db.init_db(old)
    db.insert_token(old, "alice", "h2", "g3_bbbbbbb", "g3 auth on laptop")
    assert [t.label for t in db.list_tokens(old, "alice")] == ["g3 auth on laptop", None]
