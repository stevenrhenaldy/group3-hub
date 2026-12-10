"""API tokens and GitHub OAuth login.

Public interface (implement exactly):

    TOKEN_PREFIX = "g3_"
    new_token() -> str                    "g3_" + secrets.token_urlsafe(32)
    hash_token(raw) -> str                sha256 hex of the raw token
    issue_token(conn, member) -> str      creates and stores (hash + first 10 chars as prefix),
                                          returns the raw token (shown to the user once)
    member_for_token(conn, raw) -> str | None
                                          None for malformed (no "g3_" prefix), unknown or revoked

    github_authorize_url(settings, state) -> str
        https://github.com/login/oauth/authorize?client_id=..&redirect_uri=<base_url>/auth/callback
        &scope=read:user&state=<state>&allow_signup=false   (properly URL-encoded)
    async github_login_for_code(settings, code, *, client: httpx.AsyncClient | None = None) -> str
        POST https://github.com/login/oauth/access_token (Accept: application/json) with
        client_id, client_secret, code, redirect_uri; then GET https://api.github.com/user with
        "Authorization: Bearer <access_token>"; returns the `login`. Raises OAuthError on any
        failure (HTTP error, missing access_token, missing login). `client` is injectable for tests.

    class OAuthError(Exception)

    new_csrf_token() -> str               secrets.token_urlsafe(24)
    csrf_ok(session: dict, submitted: str | None) -> bool
                                          constant-time compare with session["csrf"]
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from urllib.parse import urlencode

import httpx

from hub import db
from hub.config import Settings

TOKEN_PREFIX = "g3_"


class OAuthError(Exception):
    pass


GITHUB_AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
GITHUB_USER_URL = "https://api.github.com/user"


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def issue_token(conn: sqlite3.Connection, member: str) -> str:
    raw = new_token()
    db.insert_token(conn, member, hash_token(raw), raw[:10])
    return raw


def member_for_token(conn: sqlite3.Connection, raw: str) -> str | None:
    if not raw.startswith(TOKEN_PREFIX):
        return None
    return db.member_for_token_hash(conn, hash_token(raw))


def github_authorize_url(settings: Settings, state: str) -> str:
    query = urlencode(
        {
            "client_id": settings.github_client_id,
            "redirect_uri": f"{settings.base_url.rstrip('/')}/auth/callback",
            "scope": "read:user",
            "state": state,
            "allow_signup": "false",
        }
    )
    return f"{GITHUB_AUTHORIZE_URL}?{query}"


async def github_login_for_code(
    settings: Settings, code: str, *, client: httpx.AsyncClient | None = None
) -> str:
    if client is None:
        async with httpx.AsyncClient(timeout=10) as owned_client:
            return await github_login_for_code(settings, code, client=owned_client)

    try:
        token_response = await client.post(
            GITHUB_TOKEN_URL,
            headers={"Accept": "application/json"},
            data={
                "client_id": settings.github_client_id,
                "client_secret": settings.github_client_secret,
                "code": code,
                "redirect_uri": f"{settings.base_url.rstrip('/')}/auth/callback",
            },
        )
        token_response.raise_for_status()
        access_token = token_response.json().get("access_token")
        if not access_token:
            raise OAuthError("GitHub did not return an access token")

        user_response = await client.get(
            GITHUB_USER_URL,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        user_response.raise_for_status()
        login = user_response.json().get("login")
    except (httpx.HTTPError, ValueError, AttributeError) as exc:  # AttributeError: non-object JSON
        raise OAuthError("GitHub login request failed") from exc

    if not login:
        raise OAuthError("GitHub user response has no login")
    return login


def new_csrf_token() -> str:
    return secrets.token_urlsafe(24)


def csrf_ok(session: dict, submitted: str | None) -> bool:
    expected = session.get("csrf")
    if not expected or not submitted:
        return False
    # Encode to bytes: compare_digest raises TypeError on non-ASCII str.
    return hmac.compare_digest(expected.encode(), submitted.encode())
