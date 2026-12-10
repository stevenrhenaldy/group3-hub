from __future__ import annotations

import asyncio
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from hub import auth, db
from hub.auth import OAuthError


def test_new_token_has_prefix_and_is_unique():
    first, second = auth.new_token(), auth.new_token()

    assert first.startswith(auth.TOKEN_PREFIX)
    assert len(first) > len(auth.TOKEN_PREFIX) + 30
    assert first != second


def test_hash_token_is_sha256_hex():
    assert auth.hash_token("abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_issue_token_stores_hash_and_prefix_only(conn):
    raw = auth.issue_token(conn, "alice")

    row = conn.execute("SELECT * FROM api_tokens").fetchone()
    assert row["token_hash"] == auth.hash_token(raw)
    assert row["prefix"] == raw[:10]
    assert row["member"] == "alice"
    assert raw not in tuple(row)


def test_member_for_token_resolves_issued_token(conn):
    raw = auth.issue_token(conn, "alice")

    assert auth.member_for_token(conn, raw) == "alice"


def test_member_for_token_rejects_unknown_and_malformed(conn):
    auth.issue_token(conn, "alice")

    assert auth.member_for_token(conn, auth.new_token()) is None
    assert auth.member_for_token(conn, "not-a-g3-token") is None
    assert auth.member_for_token(conn, "") is None


def test_member_for_token_rejects_revoked_token(conn):
    raw = auth.issue_token(conn, "alice")
    token_id = db.list_tokens(conn, "alice")[0].id
    db.revoke_token(conn, "alice", token_id)

    assert auth.member_for_token(conn, raw) is None


def test_github_authorize_url_contains_expected_query(settings):
    settings.base_url = "https://hub.example.com/"

    url = auth.github_authorize_url(settings, "state-123")

    parsed = urlparse(url)
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == (
        "https://github.com/login/oauth/authorize"
    )
    query = parse_qs(parsed.query)
    assert query == {
        "client_id": ["gh-client"],
        "redirect_uri": ["https://hub.example.com/auth/callback"],
        "scope": ["read:user"],
        "state": ["state-123"],
        "allow_signup": ["false"],
    }


def test_github_authorize_url_encodes_state(settings):
    url = auth.github_authorize_url(settings, "a b&c")

    assert parse_qs(urlparse(url).query)["state"] == ["a b&c"]


def _github_handler(
    token_status: int = 200,
    token_body: dict | None = None,
    user_status: int = 200,
    user_body: dict | None = None,
):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "github.com":
            assert request.headers["Accept"] == "application/json"
            form = parse_qs(request.content.decode())
            assert form["code"] == ["the-code"]
            assert form["client_id"] == ["gh-client"]
            assert form["client_secret"] == ["gh-secret"]
            assert form["redirect_uri"] == ["http://testserver/auth/callback"]
            return httpx.Response(token_status, json=token_body or {})
        assert request.url.host == "api.github.com"
        assert request.headers["Authorization"] == "Bearer gho_token"
        return httpx.Response(user_status, json=user_body or {})

    return handler


def _login(settings, handler) -> str:
    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await auth.github_login_for_code(settings, "the-code", client=client)

    return asyncio.run(run())


def test_github_login_for_code_returns_login(settings):
    handler = _github_handler(
        token_body={"access_token": "gho_token"},
        user_body={"login": "alice-gh"},
    )

    assert _login(settings, handler) == "alice-gh"


def test_github_login_for_code_raises_on_token_http_error(settings):
    handler = _github_handler(token_status=500, token_body={"access_token": "gho_token"})

    with pytest.raises(OAuthError):
        _login(settings, handler)


def test_github_login_for_code_raises_when_access_token_missing(settings):
    handler = _github_handler(
        token_body={"error": "bad_verification_code"},
        user_body={"login": "alice-gh"},
    )

    with pytest.raises(OAuthError):
        _login(settings, handler)


def test_github_login_for_code_raises_on_user_http_error(settings):
    handler = _github_handler(
        token_body={"access_token": "gho_token"},
        user_status=401,
        user_body={"message": "Bad credentials"},
    )

    with pytest.raises(OAuthError):
        _login(settings, handler)


def test_github_login_for_code_raises_when_login_missing(settings):
    handler = _github_handler(
        token_body={"access_token": "gho_token"},
        user_body={"name": "no login field"},
    )

    with pytest.raises(OAuthError):
        _login(settings, handler)


def test_github_login_for_code_wraps_transport_errors(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down", request=request)

    with pytest.raises(OAuthError):
        _login(settings, handler)


def test_github_login_for_code_creates_own_client_when_none_given(settings, monkeypatch):
    handler = _github_handler(
        token_body={"access_token": "gho_token"},
        user_body={"login": "alice-gh"},
    )
    real_client = httpx.AsyncClient

    def client_with_mock_transport(**kwargs):
        assert kwargs == {"timeout": 10}
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(auth.httpx, "AsyncClient", client_with_mock_transport)

    assert asyncio.run(auth.github_login_for_code(settings, "the-code")) == "alice-gh"


def test_csrf_token_is_random_and_url_safe():
    first, second = auth.new_csrf_token(), auth.new_csrf_token()

    assert first != second
    assert len(first) >= 32


@pytest.mark.parametrize(
    ("session", "submitted"),
    [
        ({"csrf": "tok"}, "tok"),
    ],
)
def test_csrf_ok_accepts_matching_token(session, submitted):
    assert auth.csrf_ok(session, submitted) is True


@pytest.mark.parametrize(
    ("session", "submitted"),
    [
        ({"csrf": "tok"}, "other"),
        ({"csrf": "tok"}, None),
        ({"csrf": "tok"}, ""),
        ({}, "tok"),
        ({}, None),
        ({"csrf": ""}, ""),
        ({"csrf": "tok"}, "tökén"),
    ],
)
def test_csrf_ok_rejects_missing_or_mismatched(session, submitted):
    assert auth.csrf_ok(session, submitted) is False
