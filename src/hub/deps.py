"""FastAPI dependencies shared by api.py and web.py."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator

from fastapi import HTTPException, Request

from hub import auth, db
from hub.config import Settings
from hub.kaggle_sync import KaggleClient
from hub.registry import Registry
from hub.storage import Storage


class LoginRequired(Exception):
    """Raised by web routes when no member is logged in; main.py turns it into a redirect."""


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_registry(request: Request) -> Registry:
    return request.app.state.registry


def get_storage(request: Request) -> Storage:
    return request.app.state.storage


def get_kaggle(request: Request) -> KaggleClient:
    return request.app.state.kaggle


def get_conn(request: Request) -> Iterator[sqlite3.Connection]:
    conn = db.connect(request.app.state.settings.database_path)
    try:
        yield conn
    finally:
        conn.close()


def _is_member(request: Request, name: str) -> bool:
    team = request.app.state.registry.snapshot.team
    return any(m.name == name for m in team.members)


def api_member(request: Request) -> str:
    """Member behind the `Authorization: Bearer g3_...` header, else 401."""
    header = request.headers.get("authorization", "")
    scheme, _, raw = header.partition(" ")
    if scheme.lower() != "bearer" or not raw:
        raise HTTPException(401, "Missing token. Create one on the hub's 'My token' page.")
    conn = db.connect(request.app.state.settings.database_path)
    try:
        member = auth.member_for_token(conn, raw.strip())
    finally:
        conn.close()
    if member is None or not _is_member(request, member):
        raise HTTPException(401, "Invalid or revoked token.")
    return member


def optional_web_member(request: Request) -> str | None:
    member = request.session.get("member")
    if member and _is_member(request, member):
        return member
    return None


def web_member(request: Request) -> str:
    member = optional_web_member(request)
    if member is None:
        raise LoginRequired()
    return member
