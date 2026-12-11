"""API tokens and GitHub OAuth login.

Public interface (implement exactly):

    TOKEN_PREFIX = "g3_"
    new_token() -> str                    "g3_" + secrets.token_urlsafe(32)
    hash_token(raw) -> str                sha256 hex of the raw token
    issue_token(conn, member, label=None) -> str
                                          creates and stores (hash + first 10 chars as prefix,
                                          optional label such as "g3 auth on <host>"),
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

    class OAuthError(Exception)            str(exc) is safe to show to the user

    GitHub device login (`g3 auth`; needs "Enable Device Flow" on the OAuth app):
    async github_device_start(settings, *, client=None) -> DeviceStart
        POST https://github.com/login/device/code with client_id and scope read:user.
    async github_device_poll(settings, device_code, *, client=None) -> DevicePoll
        POST the token URL with the device_code grant. state "pending" / "slow_down" until the
        user approves, then "ok" with the GitHub login. OAuthError when it expired, was denied
        or is disabled. The GitHub access token never leaves this module.

    new_csrf_token() -> str               secrets.token_urlsafe(24)
    csrf_ok(session: dict, submitted: str | None) -> bool
                                          constant-time compare with session["csrf"]
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from dataclasses import dataclass
from typing import Literal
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
GITHUB_DEVICE_CODE_URL = "https://github.com/login/device/code"
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"

# GitHub device-flow errors -> what the member should do. Anything else is a generic failure.
DEVICE_ERRORS = {
    "expired_token": "The code expired before it was entered. Run g3 auth again.",
    "access_denied": "The login was cancelled on GitHub.",
    "device_flow_disabled": "Device login is not enabled for the hub's GitHub app. Ask an admin.",
}


@dataclass(frozen=True)
class DeviceStart:
    device_code: str  # secret: only the CLI that started the login polls with it
    user_code: str  # what the member types on GitHub
    verification_uri: str
    expires_in: int  # seconds
    interval: int  # seconds between polls


@dataclass(frozen=True)
class DevicePoll:
    state: Literal["pending", "slow_down", "ok"]
    login: str | None = None  # GitHub login, when state is "ok"


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def issue_token(conn: sqlite3.Connection, member: str, label: str | None = None) -> str:
    raw = new_token()
    db.insert_token(conn, member, hash_token(raw), raw[:10], label)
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
    except (httpx.HTTPError, ValueError, AttributeError) as exc:  # AttributeError: non-object JSON
        raise OAuthError("GitHub login request failed") from exc
    if not access_token:
        raise OAuthError("GitHub did not return an access token")
    return await _github_login(client, access_token)


async def _github_login(client: httpx.AsyncClient, access_token: str) -> str:
    """The GitHub login that owns `access_token`."""
    try:
        user_response = await client.get(
            GITHUB_USER_URL,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        user_response.raise_for_status()
        login = user_response.json().get("login")
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        raise OAuthError("GitHub login request failed") from exc
    if not login:
        raise OAuthError("GitHub user response has no login")
    return login


async def _device_request(client: httpx.AsyncClient, url: str, data: dict[str, str]) -> dict:
    """POST to a GitHub device-flow endpoint; its `error` field becomes an OAuthError."""
    try:
        response = await client.post(url, headers={"Accept": "application/json"}, data=data)
        body = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise OAuthError("GitHub login request failed") from exc
    if not isinstance(body, dict):
        raise OAuthError("GitHub login request failed")
    error = body.get("error")
    if error in ("authorization_pending", "slow_down"):
        return body
    if error:
        raise OAuthError(DEVICE_ERRORS.get(error, "GitHub refused the login. Run g3 auth again."))
    if response.is_error:
        raise OAuthError("GitHub login request failed")
    return body


async def github_device_start(
    settings: Settings, *, client: httpx.AsyncClient | None = None
) -> DeviceStart:
    if client is None:
        async with httpx.AsyncClient(timeout=10) as owned_client:
            return await github_device_start(settings, client=owned_client)
    body = await _device_request(
        client, GITHUB_DEVICE_CODE_URL, {"client_id": settings.github_client_id, "scope": "read:user"}
    )
    try:
        return DeviceStart(
            device_code=str(body["device_code"]),
            user_code=str(body["user_code"]),
            verification_uri=str(body["verification_uri"]),
            expires_in=int(body["expires_in"]),
            interval=int(body["interval"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise OAuthError("GitHub returned an incomplete device code") from exc


async def github_device_poll(
    settings: Settings, device_code: str, *, client: httpx.AsyncClient | None = None
) -> DevicePoll:
    if client is None:
        async with httpx.AsyncClient(timeout=10) as owned_client:
            return await github_device_poll(settings, device_code, client=owned_client)
    body = await _device_request(
        client,
        GITHUB_TOKEN_URL,
        {"client_id": settings.github_client_id, "device_code": device_code, "grant_type": DEVICE_GRANT},
    )
    if body.get("error") == "authorization_pending":
        return DevicePoll("pending")
    if body.get("error") == "slow_down":
        return DevicePoll("slow_down")
    access_token = body.get("access_token")
    if not access_token:
        raise OAuthError("GitHub did not return an access token")
    return DevicePoll("ok", await _github_login(client, access_token))


def new_csrf_token() -> str:
    return secrets.token_urlsafe(24)


def csrf_ok(session: dict, submitted: str | None) -> bool:
    expected = session.get("csrf")
    if not expected or not submitted:
        return False
    # Encode to bytes: compare_digest raises TypeError on non-ASCII str.
    return hmac.compare_digest(expected.encode(), submitted.encode())
