"""SQLite storage: schema and plain data-access functions.

Public interface (implement exactly; all functions take an open connection):

    connect(path) -> sqlite3.Connection        row_factory=sqlite3.Row, WAL, foreign_keys ON,
                                               check_same_thread=False, parent dir created
    init_db(conn) -> None                      executes SCHEMA and adds columns that older
                                               databases lack (idempotent)

    insert_token(conn, member, token_hash, prefix, label=None) -> int   returns the new row id
    member_for_token_hash(conn, token_hash) -> str | None           only non-revoked tokens;
                                                                    also sets last_used_at=now
    list_tokens(conn, member) -> list[TokenInfo]                     newest first, revoked included
    revoke_token(conn, member, token_id) -> bool                    False if not found / not theirs

    upsert_submissions(conn, rows) -> int       insert or update by kaggle_ref; returns count
    list_submissions(conn, *, limit=None, member=None, exp_id=None, since=None)
                                         -> list[SubmissionRow]     newest first
    best_public_scores(conn) -> dict[str, float]                    max public_score per exp_id
                                                                    (exp_id not NULL, score not NULL)

    record_submission_file(conn, kaggle_ref, labels, error) -> None one downloaded submission file:
                                                                    labels (digits) or why not
    submission_files(conn) -> dict[int, str | None]                 kaggle_ref -> labels (None if
                                                                    the file was unusable)
    get_submission(conn, kaggle_ref) -> SubmissionRow | None
    record_claim(conn, kaggle_ref, exp_id, member) -> None          a member's answer to "which
                                                                    experiment is this?"
    submission_claims(conn) -> dict[int, str]                       kaggle_ref -> exp_id

    record_weight(conn, row) -> None            insert, ignore if key exists
    list_weights(conn, exp_id) -> list[WeightRow]                   ordered by name

    set_meta(conn, key, value) -> None
    get_meta(conn, key) -> str | None

Every write commits before returning. Timestamps: datetime (UTC, tz-aware) in Python,
ISO-8601 strings in SQLite (use to_iso / from_iso).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_tokens (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    member       TEXT NOT NULL,
    token_hash   TEXT NOT NULL UNIQUE,
    prefix       TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    last_used_at TEXT,
    revoked_at   TEXT,
    label        TEXT    -- where it was made, e.g. "g3 auth on gpu-box" (NULL: web page)
);
CREATE INDEX IF NOT EXISTS api_tokens_member ON api_tokens(member);

CREATE TABLE IF NOT EXISTS submissions (
    kaggle_ref   INTEGER PRIMARY KEY,
    submitted_at TEXT NOT NULL,
    kaggle_user  TEXT NOT NULL,
    member       TEXT,
    exp_id       TEXT,
    description  TEXT NOT NULL,
    file_name    TEXT NOT NULL,
    status       TEXT NOT NULL,
    public_score REAL,
    linked_by    TEXT,   -- how exp_id was found: prefix / ledger / content / member (NULL: not linked)
    agreement    REAL    -- for content: share of test labels equal to the bundle's argmax
);
CREATE INDEX IF NOT EXISTS submissions_time ON submissions(submitted_at);
CREATE INDEX IF NOT EXISTS submissions_exp ON submissions(exp_id);

-- Labels of submission files downloaded from Kaggle to find their experiment by content.
CREATE TABLE IF NOT EXISTS submission_files (
    kaggle_ref INTEGER PRIMARY KEY,
    labels     TEXT,     -- one digit per test file, in sample_submission order
    error      TEXT,     -- why the file could not be used (then labels is NULL)
    fetched_at TEXT NOT NULL
);

-- Members' answers for submissions nothing else could link to an experiment.
CREATE TABLE IF NOT EXISTS submission_claims (
    kaggle_ref INTEGER PRIMARY KEY,
    exp_id     TEXT NOT NULL,
    member     TEXT NOT NULL,   -- who answered
    claimed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS weight_uploads (
    key          TEXT PRIMARY KEY,
    exp_id       TEXT NOT NULL,
    member       TEXT NOT NULL,
    name         TEXT NOT NULL,
    sha256       TEXT NOT NULL,
    bytes        INTEGER NOT NULL,
    uploaded_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS weight_uploads_exp ON weight_uploads(exp_id);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class TokenInfo:
    id: int
    prefix: str
    created_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None
    label: str | None = None


@dataclass(frozen=True)
class SubmissionRow:
    kaggle_ref: int
    submitted_at: datetime
    kaggle_user: str
    member: str | None
    exp_id: str | None
    description: str
    file_name: str
    status: str  # PENDING / COMPLETE / ERROR
    public_score: float | None
    linked_by: str | None = None  # how exp_id was found: "prefix", "ledger", "content", "member"
    agreement: float | None = None  # content links only: share of labels equal to the bundle's


@dataclass(frozen=True)
class WeightRow:
    key: str
    exp_id: str
    member: str
    name: str
    sha256: str
    bytes: int
    uploaded_at: datetime


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def from_iso(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _token_info(row: sqlite3.Row) -> TokenInfo:
    return TokenInfo(
        id=row["id"],
        prefix=row["prefix"],
        created_at=from_iso(row["created_at"]),
        last_used_at=from_iso(row["last_used_at"]),
        revoked_at=from_iso(row["revoked_at"]),
        label=row["label"],
    )


def _submission(row: sqlite3.Row) -> SubmissionRow:
    return SubmissionRow(
        kaggle_ref=row["kaggle_ref"],
        submitted_at=from_iso(row["submitted_at"]),
        kaggle_user=row["kaggle_user"],
        member=row["member"],
        exp_id=row["exp_id"],
        description=row["description"],
        file_name=row["file_name"],
        status=row["status"],
        public_score=row["public_score"],
        linked_by=row["linked_by"],
        agreement=row["agreement"],
    )


def _weight(row: sqlite3.Row) -> WeightRow:
    return WeightRow(
        key=row["key"],
        exp_id=row["exp_id"],
        member=row["member"],
        name=row["name"],
        sha256=row["sha256"],
        bytes=row["bytes"],
        uploaded_at=from_iso(row["uploaded_at"]),
    )


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# Columns added after the first release: (table, column, declaration).
_ADDED_COLUMNS = [
    ("submissions", "linked_by", "TEXT"),
    ("submissions", "agreement", "REAL"),
    ("api_tokens", "label", "TEXT"),
]


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    for table, column, declaration in _ADDED_COLUMNS:
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
    conn.commit()


def insert_token(
    conn: sqlite3.Connection, member: str, token_hash: str, prefix: str, label: str | None = None
) -> int:
    cursor = conn.execute(
        "INSERT INTO api_tokens (member, token_hash, prefix, created_at, label) VALUES (?, ?, ?, ?, ?)",
        (member, token_hash, prefix, to_iso(utcnow()), label),
    )
    conn.commit()
    return cursor.lastrowid


def member_for_token_hash(conn: sqlite3.Connection, token_hash: str) -> str | None:
    row = conn.execute(
        "SELECT id, member FROM api_tokens WHERE token_hash = ? AND revoked_at IS NULL",
        (token_hash,),
    ).fetchone()
    if row is None:
        return None
    conn.execute(
        "UPDATE api_tokens SET last_used_at = ? WHERE id = ?",
        (to_iso(utcnow()), row["id"]),
    )
    conn.commit()
    return row["member"]


def list_tokens(conn: sqlite3.Connection, member: str) -> list[TokenInfo]:
    rows = conn.execute(
        "SELECT * FROM api_tokens WHERE member = ? ORDER BY id DESC",
        (member,),
    ).fetchall()
    return [_token_info(row) for row in rows]


def revoke_token(conn: sqlite3.Connection, member: str, token_id: int) -> bool:
    # COALESCE keeps the original revocation time if the token was already revoked.
    cursor = conn.execute(
        "UPDATE api_tokens SET revoked_at = COALESCE(revoked_at, ?) WHERE id = ? AND member = ?",
        (to_iso(utcnow()), token_id, member),
    )
    conn.commit()
    return cursor.rowcount > 0


def upsert_submissions(conn: sqlite3.Connection, rows: Iterable[SubmissionRow]) -> int:
    params = [
        {
            "kaggle_ref": row.kaggle_ref,
            "submitted_at": to_iso(row.submitted_at),
            "kaggle_user": row.kaggle_user,
            "member": row.member,
            "exp_id": row.exp_id,
            "description": row.description,
            "file_name": row.file_name,
            "status": row.status,
            "public_score": row.public_score,
            "linked_by": row.linked_by,
            "agreement": row.agreement,
        }
        for row in rows
    ]
    conn.executemany(
        """
        INSERT INTO submissions (kaggle_ref, submitted_at, kaggle_user, member, exp_id,
                                 description, file_name, status, public_score,
                                 linked_by, agreement)
        VALUES (:kaggle_ref, :submitted_at, :kaggle_user, :member, :exp_id,
                :description, :file_name, :status, :public_score,
                :linked_by, :agreement)
        ON CONFLICT(kaggle_ref) DO UPDATE SET
            submitted_at = excluded.submitted_at,
            kaggle_user  = excluded.kaggle_user,
            member       = excluded.member,
            exp_id       = excluded.exp_id,
            description  = excluded.description,
            file_name    = excluded.file_name,
            status       = excluded.status,
            public_score = excluded.public_score,
            linked_by    = excluded.linked_by,
            agreement    = excluded.agreement
        """,
        params,
    )
    conn.commit()
    return len(params)


def list_submissions(
    conn: sqlite3.Connection,
    *,
    limit: int | None = None,
    member: str | None = None,
    exp_id: str | None = None,
    since: datetime | None = None,
) -> list[SubmissionRow]:
    clauses: list[str] = []
    params: list[object] = []
    if member is not None:
        clauses.append("member = ?")
        params.append(member)
    if exp_id is not None:
        clauses.append("exp_id = ?")
        params.append(exp_id)
    if since is not None:
        clauses.append("submitted_at >= ?")
        params.append(to_iso(since))

    sql = "SELECT * FROM submissions"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY submitted_at DESC, kaggle_ref DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)

    return [_submission(row) for row in conn.execute(sql, params).fetchall()]


def best_public_scores(conn: sqlite3.Connection) -> dict[str, float]:
    rows = conn.execute(
        """
        SELECT exp_id, MAX(public_score) AS best
        FROM submissions
        WHERE exp_id IS NOT NULL AND public_score IS NOT NULL
        GROUP BY exp_id
        """
    ).fetchall()
    return {row["exp_id"]: row["best"] for row in rows}


def record_submission_file(
    conn: sqlite3.Connection, kaggle_ref: int, labels: str | None, error: str | None
) -> None:
    conn.execute(
        """
        INSERT INTO submission_files (kaggle_ref, labels, error, fetched_at) VALUES (?, ?, ?, ?)
        ON CONFLICT(kaggle_ref) DO UPDATE SET
            labels = excluded.labels, error = excluded.error, fetched_at = excluded.fetched_at
        """,
        (kaggle_ref, labels, error, to_iso(utcnow())),
    )
    conn.commit()


def submission_files(conn: sqlite3.Connection) -> dict[int, str | None]:
    rows = conn.execute("SELECT kaggle_ref, labels FROM submission_files").fetchall()
    return {row["kaggle_ref"]: row["labels"] for row in rows}


def record_claim(conn: sqlite3.Connection, kaggle_ref: int, exp_id: str, member: str) -> None:
    conn.execute(
        """
        INSERT INTO submission_claims (kaggle_ref, exp_id, member, claimed_at) VALUES (?, ?, ?, ?)
        ON CONFLICT(kaggle_ref) DO UPDATE SET
            exp_id = excluded.exp_id, member = excluded.member, claimed_at = excluded.claimed_at
        """,
        (kaggle_ref, exp_id, member, to_iso(utcnow())),
    )
    conn.commit()


def submission_claims(conn: sqlite3.Connection) -> dict[int, str]:
    rows = conn.execute("SELECT kaggle_ref, exp_id FROM submission_claims").fetchall()
    return {row["kaggle_ref"]: row["exp_id"] for row in rows}


def get_submission(conn: sqlite3.Connection, kaggle_ref: int) -> SubmissionRow | None:
    row = conn.execute("SELECT * FROM submissions WHERE kaggle_ref = ?", (kaggle_ref,)).fetchone()
    return _submission(row) if row else None


def record_weight(conn: sqlite3.Connection, row: WeightRow) -> None:
    conn.execute(
        """
        INSERT INTO weight_uploads (key, exp_id, member, name, sha256, bytes, uploaded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(key) DO NOTHING
        """,
        (
            row.key,
            row.exp_id,
            row.member,
            row.name,
            row.sha256,
            row.bytes,
            to_iso(row.uploaded_at),
        ),
    )
    conn.commit()


def list_weights(conn: sqlite3.Connection, exp_id: str) -> list[WeightRow]:
    rows = conn.execute(
        "SELECT * FROM weight_uploads WHERE exp_id = ? ORDER BY name",
        (exp_id,),
    ).fetchall()
    return [_weight(row) for row in rows]


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        """
        INSERT INTO meta (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (key, value),
    )
    conn.commit()


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None
