# group3-hub

Tracking website and automation API for the Group 3 results registry (private repo
`stevenrhenaldy/deep-learning-final-group-3`). It is the only place holding the Cloudflare R2
credentials; members use a personal token and never handle those keys. Members submit to
Kaggle with their own accounts after the hub's quota check; the hub only reads the team's
submissions and links each one to its experiment.
Design and data model: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Local development

Requires Python 3.12 and a clone of the registry next to this repo (`../deep-learning-final-group-3`).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ../deep-learning-final-group-3 -e ".[dev]"
mkdir -p data
cat > .env <<'EOT'
HUB_SESSION_SECRET=local-dev-only
HUB_DEV_LOGIN=true
HUB_BACKGROUND_TASKS=false
EOT
```

Either keep the dev settings above, or fill `.env` with real tokens (see `.env.example`) and
set `HUB_BACKGROUND_TASKS=true` to sync the registry and Kaggle for real. With
`HUB_DEV_LOGIN=true`, `/dev-login?member=<name>` signs you in without GitHub. Never use that
setting anywhere public.

### Styles

The pages use [daisyUI](https://daisyui.com) (Tailwind CSS), built into one file with Node 20+:

```bash
npm ci
npm run build   # writes src/hub/static/app.css (not in git; the Docker build makes its own)
npm run watch   # the same, again after every template change
```

Without that file the pages work but look unstyled. Write class names in full in the templates
(`badge-success`, not `badge-{{ colour }}`), or the build leaves them out.

### Run locally

Run the app (the registry package must be importable and `G3_REPO` must point at the clone):

```bash
export G3_REPO="$PWD/../deep-learning-final-group-3"
export PYTHONPATH="$G3_REPO/src"
uvicorn --factory hub.main:create_app --reload   # http://127.0.0.1:8000
```

Tests: `pytest` (set `G3_TEST_REGISTRY` if the registry is not at `../deep-learning-final-group-3`).

## Deployment (VPS with Docker)

Traffic path: Cloudflare (proxied DNS, Taiwan-only WAF rule) → a reverse proxy on the VPS
(SafeLine) → the hub over the external `safeline-link` Docker network. The hub's port is
published on loopback only. The image is `ghcr.io/stevenrhenaldy/group3-hub` (`latest` or a
`sha-<commit>` tag).

### Prerequisites

1. **Cloudflare R2**: create a bucket. Create an R2 API token with *Object Read & Write*
   limited to that bucket. Note the account ID, access key ID and secret.
2. **GitHub OAuth App** (Settings → Developer settings → OAuth Apps): homepage
   `https://<hub-host>`, callback `https://<hub-host>/auth/callback`, and tick **Enable Device
   Flow** (needed by `g3 auth`). Note client ID and secret.
3. **Registry PAT**: fine-grained personal access token, resource owner `stevenrhenaldy`,
   repository access *only* `deep-learning-final-group-3`, permission *Contents: Read-only*.
   Also store it as the `REGISTRY_READ_TOKEN` repository secret of this repo (used by CI).
4. **Kaggle** (read-only use: list the team's submissions, download their files): log in as
   any account in the team, go to kaggle.com → Settings → API → *Generate New Token*.
   `HUB_KAGGLE_KEY` takes that token (`KGAT_…`) or the legacy key from `kaggle.json`;
   `HUB_KAGGLE_USERNAME` is the same account's username.
5. **Cloudflare DNS + WAF**: a *proxied* (orange cloud) record for `<hub-host>` pointing at the
   VPS, and Security → WAF → custom rule
   `(http.host eq "<hub-host>" and ip.src.country ne "TW")`, action *Block*.
6. **GHCR access**: if the package is private, log the VPS in once with a classic PAT that has
   only `read:packages`: `echo <pat> | docker login ghcr.io -u stevenrhenaldy --password-stdin`.

### Run

```bash
git clone https://github.com/stevenrhenaldy/group3-hub.git /opt/group3-hub && cd /opt/group3-hub
cp .env.example .env && chmod 600 .env   # fill every value; generate HUB_SESSION_SECRET as described there
mkdir -p data && sudo chown 1000:1000 data
docker compose pull hub && docker compose up -d
docker compose logs -f hub               # wait for "Application startup complete"
```

Point the reverse proxy at `http://g3-hub:8000`, then check https://<hub-host>/healthz. It
should return `{"ok": true}`.

### Operating

- **Backups**: run `scripts/backup.sh` from cron (the crontab line is at the top of that script).
  Local copies go to `backups/` (newest 14 kept); off-site mirroring to R2 and a NAS happens
  only if `rclone` is installed and `RCLONE_R2_REMOTE` / `RCLONE_NAS_TARGET` are set.
- **Updating**: build and push a new image from a dev machine
  (`docker build -t ghcr.io/stevenrhenaldy/group3-hub:latest . && docker push ghcr.io/stevenrhenaldy/group3-hub:latest`),
  then on the VPS `docker compose pull hub && docker compose up -d`. If only registry (g3) code
  changed, `docker compose restart hub` is enough (registry *data* is picked up by the sync loop).
- **Rotating secrets**: change the value in `.env`, then `docker compose up -d` (a plain
  `restart` does not re-read `.env`).
  - `HUB_SESSION_SECRET`: logs everyone out.
  - Registry PAT, Kaggle key, R2 token, GitHub OAuth secret: revoke the old one at its provider
    after the new one works.
  - Member API tokens: members manage their own tokens on `/me`.

## Members

1. Sign in with GitHub at https://<hub-host>.
2. Open **My token** (`/me`) and create a token. It is shown once.
3. Put it in your g3 config: `G3_TOKEN=...` in `~/.config/g3/env`.

## Security notes

- This repo is **public**. Never commit `.env`, `data/`, database files or tokens. `.gitignore`
  covers them; check `git status` before every commit.
- The hub's port is published on loopback only; the public way in is Cloudflare → SafeLine.
  Keep the DNS record proxied and the Taiwan-only WAF rule in place. `HUB_ALLOWED_COUNTRIES=TW`
  enforces the same in the hub, so traffic that bypasses Cloudflare (straight to the VPS IP)
  is refused too.
- API tokens are stored as SHA-256 hashes; the raw token is shown once.
- The registry token reaches git only through a per-command header, never via `.git/config`.
