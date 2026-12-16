# Stylesheet: Tailwind CSS + daisyUI. Only the generated app.css goes into the hub image.
FROM node:24-slim AS css
WORKDIR /build
COPY package.json package-lock.json ./
RUN npm ci --no-fund --no-audit
COPY styles/ ./styles/
COPY src/hub/templates/ ./src/hub/templates/
RUN npm run build

# Hub image. Runtime state lives in /data (bind-mounted from ./data on the host).
# The g3 package is NOT baked in: scripts/entrypoint.sh clones the private registry
# into /data/registry at container start and puts it on PYTHONPATH.
FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/stevenrhenaldy/group3-hub" \
      org.opencontainers.image.description="Group 3 hub: tracking website and automation API"

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Fixed uid 1000 so the host's ./data directory can be owned by the same id.
RUN useradd --uid 1000 --create-home hub \
    && mkdir -p /data \
    && chown hub:hub /data

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY --from=css /build/src/hub/static/app.css ./src/hub/static/app.css

RUN pip install --no-cache-dir . \
    && chmod 0755 /app/scripts/entrypoint.sh

ENV HUB_DATABASE_PATH=/data/hub.sqlite3 \
    HUB_REGISTRY_DIR=/data/registry \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# /healthz returns {"ok": true} once the registry snapshot is loaded (HTTP 200 either way),
# so the body is checked, not just the status. start-period covers the first clone and sync.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import json, sys, urllib.request; sys.exit(0 if json.load(urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)).get('ok') is True else 1)"]

USER hub

ENTRYPOINT ["/app/scripts/entrypoint.sh"]
