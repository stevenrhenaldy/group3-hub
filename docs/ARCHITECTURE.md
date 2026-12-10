# group3-hub architecture

The hub is the team's tracking website and automation API for the Group 3 results
registry (private repo `stevenrhenaldy/deep-learning-final-group-3`). It is the **only**
place that holds the Cloudflare R2 and Kaggle credentials: members authenticate to the hub
with a personal token and never handle those keys.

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
   Kaggle API     (hub.kaggle_sync) ◀──────────┘  list team submissions, submit
```

- **g3 package**: the hub imports `g3` (team config, record schema, metrics, quota policy,
  submission order) from the registry clone: `PYTHONPATH=$HUB_REGISTRY_DIR/src` and
  `G3_REPO=$HUB_REGISTRY_DIR`. After each registry pull the g3 caches are cleared so
  `team.yaml` / records are re-read. Changes to g3 *code* need a container restart.
- **Python 3.12**, FastAPI, Jinja2 + Bootstrap 5 (CDN), stdlib `sqlite3` (no ORM),
  `httpx` (GitHub OAuth), `boto3` (R2), `kaggle` (Kaggle API), `pydantic-settings`.

## Modules (src/hub)

| Module | Owns | Notes |
|---|---|---|
| `config.py` | `Settings` (env vars `HUB_*`) | done |
| `deps.py` | FastAPI dependencies, `LoginRequired` | done |
| `db.py` | SQLite schema + data access | plain functions taking a `sqlite3.Connection` |
| `auth.py` | API tokens, GitHub OAuth | tokens stored as sha256 hashes only |
| `registry.py` | git clone/pull, `Snapshot` of team + experiments | thread-safe snapshot swap |
| `kaggle_sync.py` | Kaggle list/submit, attribution, today's counts | blocking I/O, call via threadpool |
| `storage.py` | R2 presigned URLs | blocking I/O |
| `status.py` | quota status, experiment summaries, best public scores | shared by api.py and web.py |
| `api.py` | `/api/v1/*` JSON routes | `APIRouter` named `router` |
| `web.py` | HTML pages + login/logout | `APIRouter` named `router`, templates in `templates/` |
| `main.py` | `create_app()`, middleware, background loops | |

Every module has a docstring with its exact public interface. **Do not change a public
signature without updating this file and every caller.**

## Data model (SQLite, `db.SCHEMA`)

- `api_tokens(id, member, token_hash UNIQUE, prefix, created_at, last_used_at, revoked_at)`
- `submissions(kaggle_ref PK, submitted_at, kaggle_user, member, exp_id, description,
  file_name, status, public_score)`: mirror of the team's Kaggle submissions, attributed.
- `weight_uploads(key PK, exp_id, member, name, sha256, bytes, uploaded_at)`
- `meta(key PK, value)`: e.g. `registry_commit`, `registry_synced_at`, `kaggle_synced_at`,
  `kaggle_sync_error`.

All timestamps are ISO-8601 UTC strings with `+00:00`.

## Submission attribution (kaggle_sync.attribute)

1. If the Kaggle user is the **hub account** (`HUB_KAGGLE_USERNAME`) and the description
   starts with `[<member>][<exp-id>]` naming a team member, that member and exp-id are used
   (the hub wrote that prefix itself).
2. Otherwise the member is `team.member_by_kaggle(kaggle_user)` (may be `None`), and the
   exp-id comes from a `[<member>][<exp-id>]` prefix if present.
3. If still no exp-id, `ledger/pre_registry_submissions.yaml` is matched by `file_name`
   (and its member is used if the member is still unknown).

Today's quota counts = submissions since 00:00 UTC with `status != "ERROR"`, grouped by
member (`None` = unattributed), fed to `g3.quota.decide`.

## API (all JSON, `Authorization: Bearer <token>`)

| Method & path | Purpose |
|---|---|
| `GET /api/v1/me` | `{member, is_admin}` |
| `GET /api/v1/quota` | today's quota from the DB (synced) for the caller |
| `GET /api/v1/experiments` | list of merged experiments with CV, best public score |
| `GET /api/v1/submissions?limit=` | recent submissions |
| `POST /api/v1/weights/presign` | `{exp_id, filename, sha256, bytes}` → upload URL + headers, or `exists` |
| `POST /api/v1/weights/complete` | `{key}` → verifies the object, records it, returns weights.json entry |
| `GET /api/v1/experiments/{id}/weights` | presigned download URLs for a model / ensemble's models |
| `POST /api/v1/submissions` | `{exp_id, message, test_sha256, dry_run, force}` → quota check + Kaggle submit |

Errors: `{"detail": "<human readable>"}` with 400/401/403/404/409/422/429/503.

### Weight upload rules
- Caller must be the experiment owner (`exp_id` prefix). The bundle need **not** be merged yet.
- `filename` matches `^[A-Za-z0-9._-]{1,128}$`, `sha256` is 64 lowercase hex,
  `0 < bytes <= 2 GiB`.
- Key: `weights/<owner>/<exp-id>/<sha256>/<filename>` (same scheme as before).
- Presigned PUT signs `x-amz-checksum-sha256` (base64 of the digest), so R2 rejects
  different bytes. URL lifetime 15 min.
- `complete` HEADs the object, checks size, inserts into `weight_uploads`, returns
  `{name, sha256, bytes, key}` (the weights.json entry).

### Submission rules (`POST /api/v1/submissions`)
1. Experiment must exist in the **merged** registry snapshot, else 404.
2. `test_sha256` must equal the snapshot's `cv.json["test_sha256"]`, else 409
   (the member's local bundle differs from main, or the hub has not synced yet).
3. `g3.bundle.validate_bundle` must have no errors, else 422.
4. Under a process-wide lock: fetch fresh Kaggle submissions, upsert them, compute today's
   counts, `g3.quota.decide(..., force=force)`. `force` overrides the member's daily share
   before the open time (decision `forced: true`), never the team limit.
5. `dry_run` → return the decision (allowed or not) without submitting; otherwise a refused
   decision → 429 with the reason.
6. Write `<team_id>_submission.csv` (`filename,label`, `g3.data.test_filenames()` order,
   `argmax(test_logits)`), submit with description `[<member>][<exp-id>] <message>`
   (`[<member>][<exp-id>] (forced) <message>` when forced),
   then sync again. Response includes the decision and description.

## Web pages (GitHub login required; member = `team.member_by_github(login)`)

`/` dashboard · `/experiments` · `/experiments/{id}` · `/submissions` · `/me` (tokens) ·
`/login` · `/auth/callback` · `/logout`. Non-members get a 403 page.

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
