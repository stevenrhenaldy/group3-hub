"""HTML pages (Jinja2 + daisyUI) and GitHub login.

Templates live in src/hub/templates (base.html + one per page); static/ holds hub.js
and app.css, which `npm run build` generates from styles/app.css (see README, "Styles").
Use `templates = Jinja2Templates(directory=Path(__file__).parent / "templates")`.
Times are shown in Asia/Taipei (team.quota.timezone). Data comes from
`request.app.state.registry.snapshot` and the db (deps.get_conn). Use hub.status
(quota_status, experiment_summaries, public_best_scores) so pages match the API exactly.

Routes:
GET  /login            ?next= ; page with a "Sign in with GitHub" button; if
                       settings.github_client_id is empty, show "login not configured".
GET  /auth/start       ?next= ; state = secrets.token_urlsafe(24) stored in session with next;
                       redirect to auth.github_authorize_url(settings, state)
GET  /auth/callback    ?code&state ; verify state == session state (else 400 page);
                       login = await auth.github_login_for_code(settings, code);
                       member = snapshot.team.member_by_github(login); not a member -> 403 page
                       naming the login; else session["member"] = member.name,
                       session["csrf"] = auth.new_csrf_token(), redirect to next (only if it
                       starts with "/" and not "//"; else "/").
GET  /dev-login        ?member= ; only when settings.dev_login (else 404). Same session setup.
POST /logout           CSRF-checked form; clears session; redirect "/login".
GET  /                 dashboard (web_member): today's quota (team used / 20, extra pool,
                       per-member counts, opens_at / resets_at in Taipei time), the 10 latest
                       submissions, the 5 best experiments by CV and the 5 best by public
                       score (status.ranked), sync status
                       (db meta registry_synced_at, registry_commit[:7], kaggle_synced_at,
                       kaggle_sync_error).
GET  /experiments      table: id (link), owner, kind, CV, public best, params (M), verdict,
                       tags, conclusion; query filters ?owner=&tag=&kind=; ranked by
                       ?sort=cv (default) or ?sort=public, best first.
GET  /experiments/{id} record fields, CV per user / per K (cv.json), components (ensemble),
                       weights files (weights.json), its submissions, status.benchmark (a paired
                       comparison with the best other experiment by CV), submissions filed
                       under another name with the same predictions (status.same_predictions)
                       and a link to the bundle's code/ folder on GitHub. 404 if unknown.
GET  /final            status.final_status: the shortlist for the two final picks, what each
                       still needs (weights in R2, inference script), who has to upload what,
                       the test-prediction agreement between candidates, and the deadline.
GET  /waiting          status.waiting_on: per member, the models whose weights are not in the
                       registry (those the final shortlist needs first), submissions without
                       an experiment, and a reminder text to paste in the team chat. The
                       dashboard shows each member their own part.
GET  /submissions      all submissions table (time Taipei, member, exp link, description,
                       status, public score); ?member= filter. Rows that
                       kaggle_sync.needs_experiment and that the viewer submitted (any row for
                       an admin) get a "which experiment?" form.
POST /submissions/{ref}/experiment   CSRF-checked form field exp_id (a merged experiment):
                       db.record_claim + link the row now (kaggle_sync.link_by_claim);
                       403 page unless allowed as above; redirect /submissions.
GET  /me               member's tokens (prefix, created, last used, revoked) + "Create token"
                       form + revoke buttons; setup snippet for ~/.config/g3/env.
POST /me/tokens        CSRF-checked; auth.issue_token; render /me with the raw token shown
                       ONCE in a copyable box (do not redirect, do not store it in session).
POST /me/tokens/{id}/revoke   CSRF-checked; db.revoke_token; redirect /me.

Every page template extends base.html (navbar: Dashboard, Experiments, Submissions, My token,
member name, logout form). All forms include a hidden `csrf` input from session["csrf"].
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlencode
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from jinja2 import pass_context
from jinja2.runtime import Context

from hub import auth, db, kaggle_sync, status
from hub.config import Settings
from hub.deps import get_conn, get_registry, get_settings, optional_web_member, web_member
from hub.registry import Registry

router = APIRouter()

templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

STATIC_DIR = Path(__file__).parent / "static"


def _static_url(name: str) -> str:
    """URL of a static file that changes with its content, so no browser or Cloudflare cache
    keeps serving the previous release's file."""
    path = STATIC_DIR / name
    version = hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.is_file() else "missing"
    return f"/static/{name}?v={version}"


templates.env.globals["static_url"] = _static_url


@pass_context
def _taipei(context: Context, value: datetime | str | None) -> str:
    """Format a datetime (or ISO string) in the team timezone as MM-DD HH:MM."""
    if not value:
        return "-"
    if isinstance(value, str):
        value = db.from_iso(value)
    zone = ZoneInfo(context["request"].app.state.registry.snapshot.team.quota.timezone)
    return value.astimezone(zone).strftime("%m-%d %H:%M")


def _score(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _millions(value: int) -> str:
    return f"{value / 1_000_000:.3f}"


def _megabytes(value: int) -> str:
    return f"{value / 1_000_000:.1f}"


def _merge_query(params, **updates: str) -> str:
    """The page's query string with some parameters replaced (for sort links)."""
    return urlencode({**dict(params), **updates})


templates.env.filters.update(
    taipei=_taipei, score=_score, millions=_millions, megabytes=_megabytes,
    merge_query=_merge_query,
)


def _render(
    request: Request, name: str, status_code: int = 200, **context: object
) -> HTMLResponse:
    """Render a page with the session's member and csrf token available to base.html."""
    context.update(
        member=optional_web_member(request),
        csrf=request.session.get("csrf", ""),
    )
    return templates.TemplateResponse(request, name, context, status_code=status_code)


def _error_page(request: Request, status_code: int, title: str, message: str) -> HTMLResponse:
    return _render(request, "error.html", status_code, title=title, message=message)


def _safe_next(target: str) -> str:
    """Only same-site paths. Rejects "//host" and "/\\host", which browsers treat as off-site."""
    if target.startswith("/") and not target.startswith(("//", "/\\")):
        return target
    return "/"


def _log_in(request: Request, member: str) -> None:
    """Start a fresh session for `member` (clears old state, new csrf token)."""
    request.session.clear()
    request.session["member"] = member
    request.session["csrf"] = auth.new_csrf_token()


def _code_url(settings: Settings, exp_path: Path) -> str:
    """The bundle's code/ folder (or the bundle itself without one) on GitHub, on the synced branch."""
    folder = exp_path / "code" if (exp_path / "code").is_dir() else exp_path
    relative = folder.resolve().relative_to(settings.registry_dir.resolve()).as_posix()
    return f"https://github.com/{settings.registry_repo}/tree/{quote(settings.registry_branch)}/{quote(relative)}"


def _team_members(registry: Registry) -> list[str]:
    return [m.name for m in registry.snapshot.team.members]


def _may_answer(row: db.SubmissionRow, member: str, registry: Registry) -> bool:
    """The submitter, or an admin, may say which experiment a submission is."""
    snapshot = registry.snapshot
    return kaggle_sync.needs_experiment(row, snapshot) and (
        row.member == member or snapshot.team.is_admin(member)
    )


def _to_answer(rows: list[db.SubmissionRow], member: str, registry: Registry) -> set[int]:
    return {row.kaggle_ref for row in rows if _may_answer(row, member, registry)}


def _experiment_choices(registry: Registry, member: str) -> list[str]:
    """Merged experiment ids, the member's own first."""
    return sorted(registry.snapshot.experiments, key=lambda exp_id: (exp_id.split("-", 1)[0] != member, exp_id))


# ----------------------------------------------------------------- login / logout


@router.get("/login")
def login_page(
    request: Request,
    next_url: str = Query("/", alias="next"),
    settings: Settings = Depends(get_settings),
    registry: Registry = Depends(get_registry),
) -> HTMLResponse:
    return _render(
        request,
        "login.html",
        next_url=_safe_next(next_url),
        github_enabled=bool(settings.github_client_id),
        dev_members=_team_members(registry) if settings.dev_login else [],
    )


@router.get("/auth/start")
def auth_start(
    request: Request,
    next_url: str = Query("/", alias="next"),
    settings: Settings = Depends(get_settings),
) -> Response:
    if not settings.github_client_id:
        return _error_page(request, 503, "Login not configured", "GitHub login is not set up on this hub.")
    state = secrets.token_urlsafe(24)
    request.session["oauth_state"] = state
    request.session["oauth_next"] = _safe_next(next_url)
    return RedirectResponse(auth.github_authorize_url(settings, state), status_code=303)


@router.get("/auth/callback")
async def auth_callback(
    request: Request,
    code: str = "",
    state: str = "",
    settings: Settings = Depends(get_settings),
    registry: Registry = Depends(get_registry),
) -> Response:
    expected = request.session.pop("oauth_state", None)
    if not expected or not code or not secrets.compare_digest(expected.encode(), state.encode()):
        return _error_page(request, 400, "Login failed", "The login link is invalid or has expired. Please try again.")
    try:
        login = await auth.github_login_for_code(settings, code)
    except auth.OAuthError:
        return _error_page(request, 400, "Login failed", "GitHub did not complete the login. Please try again.")
    member = registry.snapshot.team.member_by_github(login)
    if member is None:
        return _error_page(
            request,
            403,
            "Not a team member",
            f"The GitHub account {login} is not listed in team.yaml. "
            "Ask an admin to add you to team.yaml.",
        )
    next_url = request.session.get("oauth_next", "/")
    _log_in(request, member.name)
    return RedirectResponse(next_url, status_code=303)


@router.get("/dev-login")
def dev_login(
    request: Request,
    member: str,
    settings: Settings = Depends(get_settings),
    registry: Registry = Depends(get_registry),
) -> Response:
    if not settings.dev_login:
        return _error_page(request, 404, "Not found", "This page does not exist.")
    if member not in _team_members(registry):
        return _error_page(request, 403, "Not a team member", f"{member} is not a team member.")
    _log_in(request, member)
    return RedirectResponse("/", status_code=303)


@router.post("/logout")
def logout(request: Request, csrf: str = Form("")) -> Response:
    if not auth.csrf_ok(request.session, csrf):
        return _error_page(request, 403, "Form expired", "Please reload the page and try again.")
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


# ----------------------------------------------------------------- pages


@router.get("/")
def dashboard(
    request: Request,
    member: str = Depends(web_member),
    conn=Depends(get_conn),
    registry: Registry = Depends(get_registry),
) -> HTMLResponse:
    snapshot = registry.snapshot
    unanswered = [
        row for row in db.list_submissions(conn, member=member)
        if row.exp_id not in snapshot.experiments and _may_answer(row, member, registry)
    ]
    summaries = status.experiment_summaries(conn, snapshot)
    todo = next((t for t in status.waiting_on(conn, snapshot) if t.member == member), None)
    return _render(
        request,
        "dashboard.html",
        unanswered=len(unanswered),
        weights_needed=todo.needed if todo else [],
        quota=status.quota_status(conn, snapshot.team, member, db.utcnow()),
        recent=db.list_submissions(conn, limit=10),
        top_cv=status.ranked(summaries, "cv")[:5],
        top_public=[r for r in status.ranked(summaries, "public") if r.public_best is not None][:5],
        registry_commit=db.get_meta(conn, "registry_commit"),
        registry_synced_at=db.get_meta(conn, "registry_synced_at"),
        kaggle_sync_error=db.get_meta(conn, "kaggle_sync_error"),
    )


@router.get("/experiments", dependencies=[Depends(web_member)])
def experiments_page(
    request: Request,
    owner: str = "",
    tag: str = "",
    kind: str = "",
    sort: str = "cv",
    conn=Depends(get_conn),
    registry: Registry = Depends(get_registry),
) -> HTMLResponse:
    snapshot = registry.snapshot
    if sort not in status.RANKINGS:
        sort = "cv"
    rows = status.ranked(status.experiment_summaries(conn, snapshot), sort)
    if owner:
        rows = [r for r in rows if r.owner == owner]
    if kind:
        rows = [r for r in rows if r.kind == kind]
    if tag:
        rows = [r for r in rows if tag in r.tags]
    return _render(
        request,
        "experiments.html",
        rows=rows,
        owners=_team_members(registry),
        owner=owner,
        tag=tag,
        kind=kind,
        sort=sort,
    )


@router.get("/experiments/{exp_id}", dependencies=[Depends(web_member)])
def experiment_page(
    request: Request,
    exp_id: str,
    conn=Depends(get_conn),
    registry: Registry = Depends(get_registry),
    settings: Settings = Depends(get_settings),
) -> HTMLResponse:
    snapshot = registry.snapshot
    exp = snapshot.experiments.get(exp_id)
    if exp is None:
        return _error_page(request, 404, "Experiment not found", f"There is no experiment {exp_id}.")
    try:
        same = status.same_predictions(conn, registry.test_logits(exp_id).argmax(axis=1))
    except (OSError, ValueError):
        same = []
    return _render(
        request,
        "experiment.html",
        exp=exp,
        public_best=status.public_best_scores(conn, snapshot).get(exp_id),
        submissions=db.list_submissions(conn, exp_id=exp_id),
        same_elsewhere=[p for p in same if p.exp_id != exp_id],
        weight_files=(exp.weights or {}).get("files", []),
        bench=status.benchmark(snapshot, exp_id),
        code_url=_code_url(settings, exp.path),
    )


@router.get("/final", dependencies=[Depends(web_member)])
def final_page(
    request: Request,
    conn=Depends(get_conn),
    registry: Registry = Depends(get_registry),
) -> HTMLResponse:
    snapshot = registry.snapshot
    return _render(
        request,
        "final.html",
        final=status.final_status(conn, snapshot),
        max_params=snapshot.team.limits.max_params,
        registry_repo=request.app.state.settings.registry_repo,
    )


@router.get("/waiting", dependencies=[Depends(web_member)])
def waiting_page(
    request: Request,
    conn=Depends(get_conn),
    registry: Registry = Depends(get_registry),
) -> HTMLResponse:
    return _render(
        request,
        "waiting.html",
        todos=status.waiting_on(conn, registry.snapshot),
        base_url=request.app.state.settings.base_url.rstrip("/"),
    )


@router.get("/submissions")
def submissions_page(
    request: Request,
    member: str = "",
    viewer: str = Depends(web_member),
    conn=Depends(get_conn),
    registry: Registry = Depends(get_registry),
) -> HTMLResponse:
    rows = db.list_submissions(conn, member=member or None)
    return _render(
        request,
        "submissions.html",
        rows=rows,
        to_answer=_to_answer(rows, viewer, registry),
        choices=_experiment_choices(registry, viewer),
        members=_team_members(registry),
        selected=member,
    )


@router.post("/submissions/{kaggle_ref}/experiment")
def answer_experiment(
    request: Request,
    kaggle_ref: int,
    exp_id: str = Form(""),
    csrf: str = Form(""),
    member: str = Depends(web_member),
    conn=Depends(get_conn),
    registry: Registry = Depends(get_registry),
) -> Response:
    if not auth.csrf_ok(request.session, csrf):
        return _error_page(request, 403, "Form expired", "Please reload the page and try again.")
    snapshot = registry.snapshot
    row = db.get_submission(conn, kaggle_ref)
    if row is None or not _may_answer(row, member, registry):
        return _error_page(request, 403, "Not yours to answer",
                           "Only the member who submitted it (or an admin) can say which experiment it is.")
    if exp_id not in snapshot.experiments:
        return _error_page(request, 400, "Unknown experiment",
                           f"{exp_id or 'Nothing'} is not a merged experiment. Merge its bundle first.")
    db.record_claim(conn, kaggle_ref, exp_id, member)
    db.upsert_submissions(conn, [kaggle_sync.link_by_claim(row, snapshot, exp_id)])
    return RedirectResponse("/submissions", status_code=303)


@router.get("/me")
def me_page(
    request: Request,
    member: str = Depends(web_member),
    conn=Depends(get_conn),
) -> HTMLResponse:
    return _render(request, "me.html", tokens=db.list_tokens(conn, member), new_token=None)


@router.post("/me/tokens")
def create_token(
    request: Request,
    csrf: str = Form(""),
    member: str = Depends(web_member),
    conn=Depends(get_conn),
) -> Response:
    if not auth.csrf_ok(request.session, csrf):
        return _error_page(request, 403, "Form expired", "Please reload the page and try again.")
    raw = auth.issue_token(conn, member)
    # Shown once in this response only; never stored in the session or redirected to.
    return _render(
        request, "me.html", tokens=db.list_tokens(conn, member), new_token=raw
    )


@router.post("/me/tokens/{token_id}/revoke")
def revoke_token(
    request: Request,
    token_id: int,
    csrf: str = Form(""),
    member: str = Depends(web_member),
    conn=Depends(get_conn),
) -> Response:
    if not auth.csrf_ok(request.session, csrf):
        return _error_page(request, 403, "Form expired", "Please reload the page and try again.")
    db.revoke_token(conn, member, token_id)
    return RedirectResponse("/me", status_code=303)
