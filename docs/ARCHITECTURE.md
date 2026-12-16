# group3-hub architecture

The hub is the team's tracking website and automation API for the Group 3 results
registry (private repo `stevenrhenaldy/deep-learning-final-group-3`). It is the **only**
place that holds the Cloudflare R2 credentials: members authenticate to the hub with a
personal token and never handle those keys. It also enforces the submission quota and links
every team submission on Kaggle to its experiment. Members **submit with their own Kaggle
accounts** (`g3 submit` asks the hub first, then runs the member's `kaggle` CLI); the hub's
Kaggle key is only used to read the team's submissions.

## Components

```
members' g3 CLI ──Bearer token──▶  /api/v1/*  ┐
members' browser ──GitHub login─▶  /*  (pages)├─ FastAPI app (hub.main:create_app)
                                               │
                 background tasks ─────────────┤  registry sync  (git pull every 2 min)
                                               │  kaggle sync    (submission list every 5 min)
                                               │
   SQLite (hub.db) ◀───────────────────────────┤  tokens, submissions, weight uploads, meta
   registry clone (hub.registry) ◀─────────────┤  team.yaml, results/*, ledger/, g3 package
   Cloudflare R2  (hub.storage) ◀──────────────┤  presigned PUT/GET, content-addressed keys
   Kaggle API     (hub.kaggle_sync) ◀──────────┘  list team submissions, download their files
```

- **g3 package**: the hub imports `g3` (team config, record schema, metrics, quota policy,
  submission order) from the registry clone: `PYTHONPATH=$HUB_REGISTRY_DIR/src` and
  `G3_REPO=$HUB_REGISTRY_DIR`. After each registry pull the g3 caches are cleared so
  `team.yaml` / records are re-read. Changes to g3 *code* need a container restart.
- **Python 3.12**, FastAPI, Jinja2 + daisyUI (CSS built with npm, no JS framework), stdlib `sqlite3` (no ORM),
  `httpx` (GitHub OAuth), `boto3` (R2), `kaggle` (Kaggle API), `pydantic-settings`.

## Modules (src/hub)

| Module | Owns | Notes |
|---|---|---|
| `config.py` | `Settings` (env vars `HUB_*`) | done |
| `deps.py` | FastAPI dependencies, `LoginRequired` | done |
| `db.py` | SQLite schema + data access | plain functions taking a `sqlite3.Connection` |
| `auth.py` | API tokens, GitHub OAuth | tokens stored as sha256 hashes only |
| `registry.py` | git clone/pull, `Snapshot` of team + experiments | thread-safe snapshot swap |
| `kaggle_sync.py` | Kaggle list/download, attribution, today's counts | blocking I/O, call via threadpool |
| `matching.py` | parse submission files, match labels to bundles | pure functions |
| `storage.py` | R2 presigned URLs | blocking I/O |
| `status.py` | quota status, experiment summaries, best public scores | shared by api.py and web.py |
| `api.py` | `/api/v1/*` JSON routes | `APIRouter` named `router` |
| `web.py` | HTML pages + login/logout | `APIRouter` named `router`, templates in `templates/` |
| `main.py` | `create_app()`, middleware, background loops | |

Every module has a docstring with its exact public interface. **Do not change a public
signature without updating this file and every caller.**

## Data model (SQLite, `db.SCHEMA`)

- `api_tokens(id, member, token_hash UNIQUE, prefix, created_at, last_used_at, revoked_at, label)`
  (`label`: where the token was made, e.g. `g3 auth on gpu-box`; NULL for the web page)
- `submissions(kaggle_ref PK, submitted_at, kaggle_user, member, exp_id, description,
  file_name, status, public_score, linked_by, agreement)`: mirror of the team's Kaggle
  submissions, attributed. `linked_by` says which rule found `exp_id`.
- `submission_files(kaggle_ref PK, labels, error, fetched_at)`: labels of downloaded
  submission files (one digit per test file), or why a file was unusable.
- `submission_claims(kaggle_ref PK, exp_id, member, claimed_at)`: members' answers (rule 4).
- `weight_uploads(key PK, exp_id, member, name, sha256, bytes, uploaded_at)`
- `meta(key PK, value)`: e.g. `registry_commit`, `registry_synced_at`, `kaggle_synced_at`,
  `kaggle_sync_error`.

All timestamps are ISO-8601 UTC strings with `+00:00`.

## Submission attribution (kaggle_sync)

The **member** is always `team.member_by_kaggle(kaggle_user)` (who submitted; may be `None`).
The **experiment** comes from the first rule that finds one (`linked_by`):

1. `prefix`: the description starts with `[<member>][<exp-id>]` naming a team member.
2. `ledger`: `ledger/pre_registry_submissions.yaml`, by `kaggle_ref`, then by `file_name`
   (its member is used if the member is still unknown).
3. `content`: for COMPLETE submissions whose exp-id is not a merged experiment, the hub
   downloads the submitted file once (at most 10 per sync, failures retried next sync),
   caches its labels in `submission_files`, and compares them with `argmax(test_logits)` of
   every merged bundle. It links when the best bundle agrees on ≥ 99.5% of the test rows and
   beats the runner-up by ≥ 1 point (different models agree ~95%), or when it is the only
   bundle that agrees on every row (soups sharing runs agree on > 99%). Re-run from the cache
   every sync, so a bundle merged later still gets its submissions.
4. `member`: still nothing: the submitter (or an admin, also for unattributed ones) is
   asked on `/submissions` which experiment it is, shown with its public score. The answer
   is stored in `submission_claims` and applied every sync while rules 1-3 find nothing.

If the member is unknown, rules 3-4 use the experiment's owner.

Today's quota counts = submissions since 00:00 UTC with `status != "ERROR"`, grouped by
member (`None` = unattributed), fed to `g3.quota.decide`.

## API (all JSON, `Authorization: Bearer <token>` except the two login routes)

| Method & path | Purpose |
|---|---|
| `POST /api/v1/auth/device` | (no token) start a GitHub device login for `g3 auth` → `{device_code, user_code, verification_uri, expires_in, interval}`; 400 with GitHub's reason when it refuses (not 502: Cloudflare hides those bodies) |
| `POST /api/v1/auth/device/token` | (no token) `{device_code, label}` → `{status: pending / slow_down}`, then `{status: ok, member, token}`; 403 if the GitHub account is not in `team.yaml` |
| `GET /api/v1/me` | `{member, is_admin}` |
| `GET /api/v1/quota` | today's quota from the DB (synced) for the caller |
| `GET /api/v1/experiments` | list of merged experiments with CV, best public score |
| `GET /api/v1/submissions?limit=` | recent submissions |
| `POST /api/v1/weights/presign` | `{exp_id, filename, sha256, bytes}` → upload URL + headers, or `exists` |
| `POST /api/v1/weights/complete` | `{key}` → verifies the object, records it, returns weights.json entry |
| `GET /api/v1/experiments/{id}/weights` | presigned download URLs for a model / ensemble's models |
| `POST /api/v1/submissions` | `{exp_id, message, test_sha256, dry_run: true, force}` → quota check, the description to submit with, and `already_submitted` (submissions with the same predictions); the hub never submits: `dry_run: false` → 410 |

Errors: `{"detail": "<human readable>"}` with 400/401/403/404/409/410/422/503.

### Weight upload rules
- Caller must be the experiment owner (`exp_id` prefix). The bundle need **not** be merged yet.
- `filename` matches `^[A-Za-z0-9._-]{1,128}$`, `sha256` is 64 lowercase hex,
  `0 < bytes <= 2 GiB`.
- Key: `weights/<owner>/<exp-id>/<sha256>/<filename>` (same scheme as before).
- Presigned PUT signs `x-amz-checksum-sha256` (base64 of the digest), so R2 rejects
  different bytes. URL lifetime 15 min.
- `complete` HEADs the object, checks size, inserts into `weight_uploads`, returns
  `{name, sha256, bytes, key}` (the weights.json entry).

### Submission rules (`POST /api/v1/submissions`, then the member's own `kaggle` CLI)
1. Experiment must exist in the **merged** registry snapshot, else 404.
2. `test_sha256` must equal the snapshot's `cv.json["test_sha256"]`, else 409
   (the member's local bundle differs from main, or the hub has not synced yet).
3. `g3.bundle.validate_bundle` must have no errors, else 422.
4. Under a process-wide lock: fetch fresh Kaggle submissions (all of the team's, also those
   uploaded on the website), upsert them, compute today's counts,
   `g3.quota.decide(..., force=force)`. `force` overrides the member's daily share before
   the open time (decision `forced: true`), never the team limit.
5. Return the decision and the description `[<member>][<exp-id>] <message>`
   (`[<member>][<exp-id>] (forced) <message>` when forced).
6. `already_submitted`: every downloaded submission file (not ERROR) whose labels agree with
   the bundle's `argmax(test_logits)` on ≥ 99.5% of rows (`status.same_predictions`). `g3
   submit` refuses to upload those predictions again unless the member passes `--resubmit`.

`g3 submit` then asks the human to confirm, checks again (steps 1-5), writes
`<team_id>_submission.csv` (`filename,label`, `g3.data.test_filenames()` order,
`argmax(test_logits)`) and runs `kaggle competitions submit` with that description under the
member's own Kaggle account. The next Kaggle sync (≤ 5 min) links it by its prefix. Check and
submit are not atomic: two members submitting in the same second could both pass the check.

## Web pages (GitHub login required; member = `team.member_by_github(login)`)

`/` dashboard · `/experiments` · `/experiments/{id}` (incl. submissions with the same
predictions filed under another name) · `/submissions` (+ `POST
/submissions/{ref}/experiment`, rule 4) · `/final` (shortlist for the two final picks: CV,
`g3 compare` vs #1, weights in R2, inference script, parameter limit, who must upload what,
test-prediction agreement, countdown to `team.yaml` `final_deadline`) · `/waiting` (per member:
weights to upload, the shortlist's first, and unlinked submissions, with a reminder to copy into the
team chat; the dashboard reminds each member of their own) · `/me` (tokens) ·
`/login` · `/auth/callback` · `/logout`. Non-members get a 403 page.

## CLI login (`g3 auth`, GitHub device flow)

1. `g3 auth` → `POST /api/v1/auth/device`; the hub asks GitHub for a device code (client ID
   only, scope `read:user`) and returns it. The CLI shows `user_code` and
   https://github.com/login/device.
2. The member enters the code on any device and approves the hub's OAuth app.
3. The CLI polls `POST /api/v1/auth/device/token` every `interval` seconds (+5 on `slow_down`).
   The hub polls GitHub; once approved it gets a GitHub access token, reads the login from
   `/user`, maps it with `team.member_by_github` and issues a hub token labelled
   `g3 auth on <host>`. The GitHub token is used once and never stored or returned.
4. The CLI writes `G3_TOKEN` to `~/.config/g3/env` (folder 700, file 600) and never prints it.

The OAuth app must have **Enable Device Flow** ticked. Anyone can start a device login, but
only an approval on GitHub by a team member's account yields a token: members should enter
only codes their own `g3` printed.

## Security
- Secrets only in `.env` on the VPS (never committed). The hub repo is **public**.
- Raw API tokens are shown once; only `sha256(token)` is stored.
- Session cookie: signed (`HUB_SESSION_SECRET`), `SameSite=Lax`, `Secure` when the base URL
  is https. State-changing web forms check a per-session CSRF token.
- The registry token is passed to git via an `http.extraHeader`, never written to `.git/config`.
- Network: Cloudflare proxied DNS with a WAF rule allowing only Taiwan → SafeLine (reverse
  proxy/WAF on the VPS) → the hub over the `safeline-link` Docker network. The hub's port is
  published on loopback only. `HUB_ALLOWED_COUNTRIES=TW` makes the hub itself refuse requests
  whose `CF-IPCountry` header is not TW (or missing, i.e. not via Cloudflare); `/healthz` is exempt.
