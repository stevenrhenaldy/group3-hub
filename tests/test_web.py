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
    assert 'ml-auto">alice<' in response.text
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
    assert 'ml-auto">bob<' in client.get("/submissions").text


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
    assert re.search(r"<td>bob</td>\s*<td class=\"text-right font-mono\">1</td>", response.text)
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


def test_submissions_page_marks_links_found_by_labels(client, conn):
    import dataclasses

    db.upsert_submissions(conn, [
        dataclasses.replace(_submission(1, "bob", "bob-001-other", "uploaded by hand"),
                            linked_by="content", agreement=2618 / 2619),
        _submission(2, "alice", "alice-001-base", "[alice][alice-001-base] with prefix"),
    ])
    _login(client)
    page = client.get("/submissions").text
    assert page.count("matched by labels") == 1
    assert "matched by labels 99.96%" in page


def _unlinked(ref: int, member: str | None, **fields) -> db.SubmissionRow:
    import dataclasses

    return dataclasses.replace(_submission(ref, member, None, f"manual {ref}"), public_score=0.7123, **fields)


def test_submitter_is_asked_which_experiment_and_answers(client, conn):
    db.upsert_submissions(conn, [_unlinked(1, "alice"), _unlinked(2, "bob")])
    _login(client, "bob")  # bob is not an admin
    assert "1 of your submissions is not linked" in client.get("/").text
    page = client.get("/submissions").text
    assert page.count("Which experiment scored 0.7123?") == 1  # only his own row
    assert 'action="/submissions/2/experiment"' in page

    response = client.post("/submissions/2/experiment", data={"exp_id": "bob-001-other", "csrf": _csrf(client)},
                           follow_redirects=False)
    assert response.status_code == 303
    row = db.get_submission(conn, 2)
    assert (row.exp_id, row.linked_by) == ("bob-001-other", "member")
    assert db.submission_claims(conn) == {2: "bob-001-other"}
    assert "answered by member" in client.get("/submissions").text


def test_answer_survives_the_next_kaggle_sync(conn, registry, fake_kaggle):
    from hub import kaggle_sync

    raw = fake_kaggle.add("bobk", "uploaded by hand", csv="not a submission")
    db.record_claim(conn, raw.ref, "bob-001-other", "bob")
    kaggle_sync.sync_submissions(conn, fake_kaggle, registry.snapshot)
    row = db.get_submission(conn, raw.ref)
    assert (row.member, row.exp_id, row.linked_by) == ("bob", "bob-001-other", "member")


@pytest.mark.parametrize(("who", "ref", "exp_id", "code"), [
    ("bob", 1, "bob-001-other", 403),  # alice's submission
    ("bob", 3, "bob-001-other", 403),  # already linked by its description
    ("bob", 2, "bob-999-unmerged", 400),
])
def test_answers_are_checked(client, conn, who, ref, exp_id, code):
    db.upsert_submissions(conn, [
        _unlinked(1, "alice"), _unlinked(2, "bob"),
        _unlinked(3, "bob", exp_id="bob-001-other", linked_by="prefix"),
    ])
    _login(client, who)
    response = client.post(f"/submissions/{ref}/experiment", data={"exp_id": exp_id, "csrf": _csrf(client)})
    assert response.status_code == code
    assert db.submission_claims(conn) == {}


def test_admin_may_answer_for_unattributed_submissions(client, conn):
    db.upsert_submissions(conn, [_unlinked(1, None)])
    _login(client, "alice")  # admin
    response = client.post("/submissions/1/experiment", data={"exp_id": "bob-001-other", "csrf": _csrf(client)},
                           follow_redirects=False)
    assert response.status_code == 303
    assert db.get_submission(conn, 1).member == "bob"  # the experiment's owner


def test_answer_needs_csrf(client, conn):
    db.upsert_submissions(conn, [_unlinked(2, "bob")])
    _login(client, "bob")
    response = client.post("/submissions/2/experiment", data={"exp_id": "bob-001-other", "csrf": "wrong"})
    assert response.status_code == 403
    assert db.submission_claims(conn) == {}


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


def test_dashboard_ranks_top_experiments_by_cv_and_by_public_score(client, conn):
    db.upsert_submissions(conn, [_submission(1, "bob", "bob-001-other", "[bob][bob-001-other] x")])
    _login(client)
    page = client.get("/").text
    assert "Top experiments by CV" in page
    public_card = page.split("Top experiments by public score", 1)[1].split("Latest submissions", 1)[0]
    # bob-001-other scored 0.5 here; alice-001-base has 0.61 from the ledger; the ensemble has none.
    assert public_card.index("alice-001-base") < public_card.index("bob-001-other")
    assert "alice-002-ens" not in public_card


def test_experiments_page_ranks_by_public_score(client, conn):
    db.upsert_submissions(conn, [_submission(1, "bob", "bob-001-other", "[bob][bob-001-other] x")])
    _login(client)
    page = client.get("/experiments", params={"sort": "public", "owner": ""}).text
    order = [page.index(i) for i in ("alice-001-base", "bob-001-other", "alice-002-ens")]
    assert order == sorted(order)
    assert 'href="?sort=cv&amp;owner="' in page  # header links keep the other filters
    assert client.get("/experiments", params={"sort": "nonsense"}).status_code == 200


def test_experiment_page_compares_with_the_best_cv(client, registry):
    snapshot = registry.snapshot
    by_cv = sorted(snapshot.experiments, key=lambda e: -snapshot.experiments[e].cv["macro_f1"])
    leader, other = by_cv[0], by_cv[-1]
    _login(client)

    page = client.get(f"/experiments/{other}").text
    assert "vs best CV" in page
    assert f'href="/experiments/{leader}"' in page
    assert "95% interval" in page and "users" in page

    page = client.get(f"/experiments/{leader}").text
    assert "vs runner-up" in page


# ------------------------------------------------------------------ final page, duplicates, labels


def test_final_page_lists_candidates_missing_weights_and_agreement(client):
    _login(client)
    page = client.get("/final").text
    assert "Final package" in page and "final/SELECTION.md" in page
    assert "Weights not in R2 yet" in page and "<strong>bob</strong>" in page
    assert "Test-prediction agreement" in page
    assert 'data-countdown="2026-12-30T23:55:00+08:00"' in page
    assert all(exp_id in page for exp_id in ("alice-001-base", "bob-001-other", "alice-002-ens"))


def test_final_page_needs_login(client):
    response = client.get("/final", follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"].startswith("/login")


def test_experiment_page_shows_same_predictions_filed_under_another_name(client, conn, registry):
    labels = "".join(map(str, registry.test_logits("alice-001-base").argmax(axis=1)))
    db.upsert_submissions(conn, [
        _submission(1, "bob", "bob-001-other", "filed as bob's"),
        _submission(2, "alice", "alice-001-base", "[alice][alice-001-base] its own"),
    ])
    db.record_submission_file(conn, 1, labels, None)
    db.record_submission_file(conn, 2, labels, None)
    _login(client)
    page = client.get("/experiments/alice-001-base").text
    assert "Already on Kaggle under another name" in page
    section = page.split("Already on Kaggle under another name")[1]
    assert "bob-001-other" in section and "100.0%" in section
    assert "Already on Kaggle under another name" not in client.get("/experiments/bob-001-other").text


def test_me_page_shows_where_each_token_came_from(client, conn):
    auth.issue_token(conn, "alice", "g3 auth on gpu-box")
    _login(client)
    page = client.get("/me").text
    assert "g3 auth on gpu-box" in page and "g3 auth" in page


def test_experiment_page_links_to_the_code_folder_on_github(client, fake_registry):
    _login(client)
    repo = "https://github.com/stevenrhenaldy/deep-learning-final-group-3/tree/main"
    assert f'href="{repo}/results/alice/alice-001-base/code"' in client.get("/experiments/alice-001-base").text
    import shutil

    shutil.rmtree(fake_registry / "results" / "bob" / "bob-001-other" / "code")
    assert f'href="{repo}/results/bob/bob-001-other"' in client.get("/experiments/bob-001-other").text


# ------------------------------------------------------------------ waiting on, experiment search


def test_waiting_page_lists_missing_weights_with_a_reminder(client):
    _login(client, "alice")
    page = client.get("/waiting").text
    assert 'id="bob"' in page and "/experiments/bob-001-other" in page
    assert "Hi bob!" in page and "/waiting#bob" in page
    assert "Hi alice!" not in page


def test_waiting_page_needs_login(client):
    response = client.get("/waiting", follow_redirects=False)
    assert response.status_code == 303


def test_only_the_owner_is_reminded_on_the_dashboard(client):
    _login(client, "bob")
    page = client.get("/").text
    assert "Please upload your weights" in page and 'href="/waiting#bob"' in page
    _login(client, "alice")
    assert "Please upload your weights" not in client.get("/").text


def test_submissions_page_lists_the_experiments_once(client, conn):
    db.upsert_submissions(conn, [_unlinked(ref, "bob") for ref in (1, 2, 3)])
    _login(client, "bob")
    page = client.get("/submissions").text
    assert page.count('list="experiment-choices"') == 3
    assert page.count('<datalist id="experiment-choices">') == 1
    assert page.count('<option value="alice-001-base">') == 1


def test_static_files_are_versioned_by_content(client):
    page = client.get("/login").text
    url = re.search(r'src="(/static/hub\.js\?v=[0-9a-f]{12})"', page).group(1)
    assert client.get(url).status_code == 200
