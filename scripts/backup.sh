#!/usr/bin/env bash
# Snapshot the hub's SQLite database on the VPS host, keep the newest 14, and optionally
# mirror backups off-site with rclone.
#
# Crontab line (daily at 03:15, as a user that may run docker; output goes to a log file):
#   15 3 * * * cd /opt/group3-hub && RCLONE_R2_REMOTE=r2:group3-hub-bucket RCLONE_NAS_TARGET=nas:group3-backups ./scripts/backup.sh >> /var/log/group3-hub-backup.log 2>&1
#
# - "cd /opt/group3-hub" matters: docker compose must find docker-compose.yml and .env.
# - RCLONE_R2_REMOTE / RCLONE_NAS_TARGET are optional; without them only local backups are made.
# - The copy uses sqlite3's online backup API inside the container, so it is consistent even
#   while the hub is writing (a plain file copy of a live WAL database may not be).
set -euo pipefail

# Run from the repo root regardless of where cron starts us.
cd "$(dirname "$0")/.."

mkdir -p backups
stamp="$(date -u +%Y%m%d-%H%M)"
dest="backups/hub-${stamp}.sqlite3"

# /data inside the container is ./data on the host.
docker compose exec -T hub python -c "import sqlite3; s=sqlite3.connect('/data/hub.sqlite3'); d=sqlite3.connect('/data/backup.sqlite3'); s.backup(d); d.close()"
mv data/backup.sqlite3 "$dest"
echo "backup: wrote $dest"

# Keep the newest 14 local backups (ls -t sorts newest first; tail skips the 14 newest).
{ ls -1t backups/hub-*.sqlite3 2>/dev/null || true; } | tail -n +15 | xargs -r rm -f --

if command -v rclone >/dev/null 2>&1; then
    if [[ -n "${RCLONE_R2_REMOTE:-}" && -n "${RCLONE_NAS_TARGET:-}" ]]; then
        # Mirror the R2 bucket to the NAS (sync also removes NAS copies of deleted objects).
        rclone sync "$RCLONE_R2_REMOTE" "$RCLONE_NAS_TARGET/r2"
        rclone copy backups "$RCLONE_NAS_TARGET/sqlite"
        echo "backup: rclone mirror done"
    else
        echo "backup: rclone installed but RCLONE_R2_REMOTE / RCLONE_NAS_TARGET not set; skipping off-site copy"
    fi
fi
