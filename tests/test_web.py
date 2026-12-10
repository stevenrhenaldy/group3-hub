"""Tests for the HTML pages, GitHub login (mocked) and CSRF protection."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

import pytest
import yaml

from hub import auth, db, status
from hub.auth import OAuthError


def _login(client, member: str = "alice") -> None:
    response = client.get(f"/dev-login?member={member}", follow_redirects=False)
    assert response.status_code == 303


def _csrf(client, path: str = "/me") -> str:
    """Read the session's csrf token from a rendered form."""
    match = re.search(r'name="csrf" value="([^"]+)"', client.get(path).text)
    assert match, "no csrf field on page"
    return match.group(1)


def _start_login(client, next_url: str = "/") -> str:
    """Start the OAuth flow and return the state GitHub would echo back."""
    response = client.get("/auth/start", params={"next": next_url}, follow_redirects=False)
    assert response.status_code == 303
    return parse_qs(urlparse(response.headers["location"]).query)["state"][0]


def _submission(ref: int, member: str | None, exp_id: str | None, description: str) -> db.SubmissionRow:
    return db.SubmissionRow(
        kaggle_ref=ref,
        submitted_at=db.utcnow(),
        kaggle_user="someone",
        member=member,
        exp_id=exp_id,
        description=description,
        file_name="sub.csv",
        status="COMPLETE",
        public_score=0.5,
    )


# ----------------------------------------------------------------- login and session


def test_protected_page_redirects_to_login(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/login?next=/"


def test_login_page_offers_github_sign_in(client):
    response = client.get("/login", params={"next": "/experiments"})
    assert response.status_code == 200
    assert "Sign in with GitHub" in response.text
    assert "/auth/start?next=/experiments" in response.text


def test_dev_login_then_dashboard(client, conn, registry):
    _login(client, "alice")
    response = client.get("/")
    assert response.status_code == 200
    assert 'navbar-text me-3">alice<' in response.text
    top_id = status.experiment_summaries(conn, registry.snapshot)[0].id
    assert top_id in response.text


def test_dev_login_unknown_member_is_forbidden(client):
    response = client.get("/dev-login?member=mallory", follow_redirects=False)
    assert response.status_code == 403
    assert "mallory is not a team member" in response.text


def test_dev_login_disabled_is_404(client, settings):
    settings.dev_login = False
    assert client.get("/dev-login?member=alice").status_code == 404


def test_logout_clears_session(client):
    _login(client)
    response = client.post("/logout", data={"csrf": _csrf(client)}, follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"
    assert client.get("/", follow_redirects=False).status_code == 303


def test_logout_without_csrf_is_forbidden(client):
    _login(client)
    assert client.post("/logout", data={"csrf": "wrong"}).status_code == 403
    assert client.get("/").status_code == 200


# ----------------------------------------------------------------- GitHub OAuth


def test_auth_start_redirects_to_github(client):
    response = client.get("/auth/start", params={"next": "/experiments"}, follow_redirects=False)
    assert response.status_code == 303
    location = urlparse(response.headers["location"])
    assert location.scheme == "https"
    assert location.netloc == "github.com"
    assert location.path == "/login/oauth/authorize"
    assert parse_qs(location.query)["state"][0]


def test_callback_with_wrong_state_is_400(client):
    _start_login(client)
    response = client.get(
        "/auth/callback", params={"code": "abc", "state": "wrong"}, follow_redirects=False
    )
    assert response.status_code == 400


def test_callback_logs_in_member_and_redirects_to_next(client, monkeypatch):
    async def fake_login(settings, code, **kwargs):
        assert code == "the-code"
        return "bob-gh"

    monkeypatch.setattr(auth, "github_login_for_code", fake_login)
    state = _start_login(client, "/submissions")
    response = client.get(
        "/auth/callback", params={"code": "the-code", "state": state}, follow_redirects=False
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/submissions"
    assert 'navbar-text me-3">bob<' in client.get("/submissions").text


def test_callback_non_member_gets_403_naming_login(client, monkeypatch):
    async def fake_login(settings, code, **kwargs):
        return "stranger-gh"

    monkeypatch.setattr(auth, "github_login_for_code", fake_login)
    state = _start_login(client)
    response = client.get(
        "/auth/callback", params={"code": "c", "state": state}, follow_redirects=False
    )
    assert response.status_code == 403
    assert "stranger-gh" in response.text
    assert "team.yaml" in response.text


def test_callback_oauth_error_is_400(client, monkeypatch):
    async def failing_login(settings, code, **kwargs):
        raise OAuthError("GitHub login request failed")

    monkeypatch.setattr(auth, "github_login_for_code", failing_login)
    state = _start_login(client)
    response = client.get(
        "/auth/callback", params={"code": "c", "state": state}, follow_redirects=False
    )
    assert response.status_code == 400


@pytest.mark.parametrize("next_url", ["//evil.com", "/\\evil.com", "https://evil.com"])
def test_next_only_allows_local_paths(client, monkeypatch, next_url):
    async def fake_login(settings, code, **kwargs):
        return "bob-gh"

    monkeypatch.setattr(auth, "github_login_for_code", fake_login)
    state = _start_login(client, next_url)
    response = client.get(
        "/auth/callback", params={"code": "c", "state": state}, follow_redirects=False
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/"


# ----------------------------------------------------------------- pages


def test_dashboard_shows_member_counts(client, conn):
    db.upsert_submissions(conn, [_submission(1, "bob", "bob-001-other", "bob run")])
    _login(client)
    response = client.get("/")
    assert re.search(r"<td>bob</td>\s*<td class=\"text-end font-monospace\">1</td>", response.text)
    assert "bob-001-other" in response.text


def test_experiments_filter_by_owner_kind_and_tag(client):
    _login(client)
    by_owner = client.get("/experiments", params={"owner": "bob"}).text
    assert "bob-001-other" in by_owner
    assert "alice-001-base" not in by_owner

    by_kind = client.get("/experiments", params={"kind": "ensemble"}).text
    assert "alice-002-ens" in by_kind
    assert "bob-001-other" not in by_kind

    by_tag = client.get("/experiments", params={"tag": "ensemble"}).text
    assert "alice-002-ens" in by_tag
    assert "alice-001-base" not in by_tag


def test_experiment_page_renders_and_unknown_is_404(client):
    _login(client)
    response = client.get("/experiments/alice-002-ens")
    assert response.status_code == 200
    assert "conclusion of alice-002-ens" in response.text
    assert 'href="/experiments/alice-001-base"' in response.text

    weights = client.get("/experiments/alice-001-base").text
    assert "model_u1.pt" in weights

    missing = client.get("/experiments/nobody-999-none")
    assert missing.status_code == 404
    assert "There is no experiment nobody-999-none" in missing.text


def test_submissions_page_filters_by_member(client, conn):
    db.upsert_submissions(
        conn,
        [
            _submission(1, "alice", "alice-001-base", "alice submission"),
            _submission(2, "bob", "bob-001-other", "bob submission"),
        ],
    )
    _login(client)
    response = client.get("/submissions", params={"member": "bob"}).text
    assert "bob submission" in response
    assert "alice submission" not in response


def test_registry_text_is_escaped(client, fake_registry, registry):
    record_path = fake_registry / "results" / "alice" / "alice-001-base" / "record.yaml"
    record = yaml.safe_load(record_path.read_text())
    record["title"] = "<script>alert(1)</script>"
    record_path.write_text(yaml.safe_dump(record))
    registry.load()

    _login(client)
    response = client.get("/experiments/alice-001-base")
    assert "<script>alert(1)</script>" not in response.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in response.text


# ----------------------------------------------------------------- tokens and CSRF


def test_create_token_shows_raw_token_once(client, conn):
    _login(client, "alice")
    response = client.post("/me/tokens", data={"csrf": _csrf(client)})
    assert response.status_code == 200

    tokens = set(re.findall(r"g3_[A-Za-z0-9_-]{43}", response.text))
    assert len(tokens) == 1
    token = tokens.pop()
    assert response.text.count(token) == 1
    assert "mkdir -p ~/.config/g3" in response.text
    assert auth.member_for_token(conn, token) == "alice"


def test_revoke_token(client, conn):
    _login(client, "alice")
    token = auth.issue_token(conn, "alice")
    token_id = db.list_tokens(conn, "alice")[0].id

    response = client.post(
        f"/me/tokens/{token_id}/revoke", data={"csrf": _csrf(client)}, follow_redirects=False
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/me"
    assert auth.member_for_token(conn, token) is None


def test_token_posts_without_valid_csrf_are_forbidden(client, conn):
    _login(client, "alice")
    assert client.post("/me/tokens", data={}).status_code == 403
    assert client.post("/me/tokens", data={"csrf": "wrong"}).status_code == 403
    assert db.list_tokens(conn, "alice") == []

    auth.issue_token(conn, "alice")
    token_id = db.list_tokens(conn, "alice")[0].id
    assert client.post(f"/me/tokens/{token_id}/revoke", data={}).status_code == 403
    assert db.list_tokens(conn, "alice")[0].revoked_at is None
