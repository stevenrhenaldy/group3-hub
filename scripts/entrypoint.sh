#!/usr/bin/env bash
# Container entrypoint: make sure the registry clone is present and current, then start uvicorn.
#
# The registry token is handed to git only through a per-command http.extraHeader, so it is
# never written to .git/config or embedded in the clone URL.
set -euo pipefail

: "${HUB_REGISTRY_DIR:?HUB_REGISTRY_DIR must be set}"

branch="${HUB_REGISTRY_BRANCH:-main}"
url="${HUB_REGISTRY_URL:-https://github.com/${HUB_REGISTRY_REPO:-stevenrhenaldy/deep-learning-final-group-3}.git}"

# Auth header only when a token is configured (public registries need none).
git_auth=()
if [[ -n "${HUB_REGISTRY_TOKEN:-}" ]]; then
    auth_b64="$(printf 'x-access-token:%s' "$HUB_REGISTRY_TOKEN" | base64 -w0)"
    git_auth=(-c "http.extraHeader=Authorization: Basic ${auth_b64}")
fi

if [[ ! -d "$HUB_REGISTRY_DIR/.git" ]]; then
    echo "entrypoint: cloning registry ($branch) into $HUB_REGISTRY_DIR"
    mkdir -p "$(dirname "$HUB_REGISTRY_DIR")"
    git ${git_auth[@]+"${git_auth[@]}"} clone --branch "$branch" "$url" "$HUB_REGISTRY_DIR"
else
    echo "entrypoint: updating registry ($branch) in $HUB_REGISTRY_DIR"
    # A failed fetch (e.g. GitHub unreachable) keeps the existing checkout instead of
    # crash-looping the container; the hub's own sync loop retries later.
    if git ${git_auth[@]+"${git_auth[@]}"} -C "$HUB_REGISTRY_DIR" fetch --prune origin "$branch"; then
        git -C "$HUB_REGISTRY_DIR" reset --hard "origin/$branch"
    else
        echo "entrypoint: WARNING: fetch failed, starting with the existing checkout" >&2
    fi
fi

# g3 is imported from the clone at runtime (see docs/ARCHITECTURE.md).
export G3_REPO="$HUB_REGISTRY_DIR"
export PYTHONPATH="$HUB_REGISTRY_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

# --forwarded-allow-ips "*": the hub is reachable only from SafeLine (safeline-link network)
# and the VPS loopback, and it uses forwarded headers only for client IPs in the access log
# (redirects are built from HUB_BASE_URL), so a spoofed header cannot change behaviour.
exec uvicorn --factory hub.main:create_app --host 0.0.0.0 --port 8000 \
    --proxy-headers --forwarded-allow-ips "*"
