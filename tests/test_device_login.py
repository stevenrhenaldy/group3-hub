"""GitHub device login for `g3 auth`: the GitHub calls (mocked) and the two API routes."""

from __future__ import annotations

import asyncio
from urllib.parse import parse_qs

import httpx
import pytest

from hub import auth, db
from hub.auth import OAuthError

START = {"device_code": "dev-123", "user_code": "ABCD-1234", "verification_uri": "https://github.com/login/device",
         "expires_in": 900, "interval": 5}


def _run(coro_factory, handler):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await coro_factory(client)

    return asyncio.run(run())


def _start(settings, handler):
    return _run(lambda client: auth.github_device_start(settings, client=client), handler)


def _poll(settings, handler):
    return _run(lambda client: auth.github_device_poll(settings, "dev-123", client=client), handler)


# ------------------------------------------------------------------ GitHub calls


def test_device_start_asks_github_for_a_code(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == auth.GITHUB_DEVICE_CODE_URL
        assert request.headers["Accept"] == "application/json"
        assert parse_qs(request.content.decode()) == {"client_id": ["gh-client"], "scope": ["read:user"]}
        return httpx.Response(200, json=START)

    start = _start(settings, handler)
    assert (start.user_code, start.device_code, start.interval, start.expires_in) == ("ABCD-1234", "dev-123", 5, 900)


@pytest.mark.parametrize(("body", "message"), [
    ({"error": "device_flow_disabled"}, "not enabled"),
    ({"error": "unknown_thing"}, "refused"),
    ({"user_code": "only half"}, "incomplete"),
])
def test_device_start_failures(settings, body, message):
    with pytest.raises(OAuthError, match=message):
        _start(settings, lambda request: httpx.Response(200, json=body))


def test_device_poll_pending_slow_down_and_ok(settings):
    seen = []

    def answer(body):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "api.github.com":
                assert request.headers["Authorization"] == "Bearer gho_device"
                return httpx.Response(200, json={"login": "alice-gh"})
            seen.append(parse_qs(request.content.decode()))
            return httpx.Response(200, json=body)
        return handler

    assert _poll(settings, answer({"error": "authorization_pending"})) == auth.DevicePoll("pending")
    assert _poll(settings, answer({"error": "slow_down", "interval": 10})) == auth.DevicePoll("slow_down")
    assert _poll(settings, answer({"access_token": "gho_device"})) == auth.DevicePoll("ok", "alice-gh")
    assert seen[0] == {"client_id": ["gh-client"], "device_code": ["dev-123"], "grant_type": [auth.DEVICE_GRANT]}
    assert "client_secret" not in seen[0]  # the device flow needs no secret


@pytest.mark.parametrize(("status", "body", "message"), [
    (200, {"error": "expired_token"}, "expired"),
    (200, {"error": "access_denied"}, "cancelled"),
    (200, {}, "no access token|did not return"),
    (500, ["not", "an", "object"], "failed"),
])
def test_device_poll_failures(settings, status, body, message):
    with pytest.raises(OAuthError, match=message):
        _poll(settings, lambda request: httpx.Response(status, json=body))


def test_device_poll_wraps_transport_errors(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down", request=request)

    with pytest.raises(OAuthError, match="failed"):
        _poll(settings, handler)


# ------------------------------------------------------------------ API routes


@pytest.fixture
def github(monkeypatch):
    """Fake GitHub device flow: `answers` are returned by successive polls."""
    state = {"answers": [], "polled": []}

    async def start(settings):
        return auth.DeviceStart(**START)

    async def poll(settings, device_code):
        state["polled"].append(device_code)
        answer = state["answers"].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(auth, "github_device_start", start)
    monkeypatch.setattr(auth, "github_device_poll", poll)
    return state


def test_device_routes_need_no_token(client, github):
    assert client.post("/api/v1/auth/device").json() == START
    github["answers"] = [auth.DevicePoll("pending"), auth.DevicePoll("slow_down")]
    body = {"device_code": "dev-123", "label": "gpu-box"}
    assert client.post("/api/v1/auth/device/token", json=body).json() == {"status": "pending", "member": None, "token": None}
    assert client.post("/api/v1/auth/device/token", json=body).json()["status"] == "slow_down"
    assert github["polled"] == ["dev-123", "dev-123"]


def test_device_login_issues_a_labelled_token_for_the_member(client, conn, github):
    github["answers"] = [auth.DevicePoll("ok", "Bob-GH")]  # GitHub logins are case-insensitive
    out = client.post("/api/v1/auth/device/token", json={"device_code": "dev-123", "label": "gpu\x1b-box "}).json()
    assert (out["status"], out["member"]) == ("ok", "bob")
    assert auth.member_for_token(conn, out["token"]) == "bob"
    [token] = db.list_tokens(conn, "bob")
    assert token.label == "g3 auth on gpu-box"
    assert client.get("/api/v1/me", headers={"Authorization": f"Bearer {out['token']}"}).json()["member"] == "bob"


def test_device_login_refuses_github_accounts_outside_the_team(client, conn, github):
    github["answers"] = [auth.DevicePoll("ok", "mallory")]
    response = client.post("/api/v1/auth/device/token", json={"device_code": "dev-123"})
    assert response.status_code == 403
    assert "mallory is not listed in team.yaml" in response.json()["detail"]
    assert conn.execute("SELECT COUNT(*) FROM api_tokens").fetchone()[0] == 0


def test_device_login_errors_are_shown(client, github):
    github["answers"] = [OAuthError("The code expired before it was entered. Run g3 auth again.")]
    response = client.post("/api/v1/auth/device/token", json={"device_code": "dev-123"})
    assert response.status_code == 400
    assert "expired" in response.json()["detail"]


def test_device_start_without_github_app_is_503(settings, registry):
    from fastapi.testclient import TestClient

    from hub.main import create_app

    settings.github_client_id = ""
    with TestClient(create_app(settings, registry=registry)) as c:
        response = c.post("/api/v1/auth/device")
    assert response.status_code == 503


def test_device_start_failure_is_400_so_cloudflare_keeps_the_message(client, monkeypatch):
    async def start(settings):
        raise OAuthError("Device login is not enabled for the hub's GitHub app. Ask an admin.")

    monkeypatch.setattr(auth, "github_device_start", start)
    response = client.post("/api/v1/auth/device")
    assert response.status_code == 400
    assert "not enabled" in response.json()["detail"]


def test_device_token_rejects_an_empty_code(client):
    assert client.post("/api/v1/auth/device/token", json={"device_code": ""}).status_code == 422
