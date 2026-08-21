#!/usr/bin/env bash
#
# Nightly mongodump into /opt/jobberai/backups, 14-day retention.
#
#   0 3 * * * /opt/jobberai/backend/scripts/backup_mongo.sh >> /var/log/jobberai-backup.log 2>&1
#
# This backs up application data ONLY. It does NOT protect ENCRYPTION_KEY, and
# a restore without that key gives you every user's API credentials as
# undecryptable ciphertext. Back the key up separately, off this VM.
set -euo pipefail

BACKUP_DIR="${BACKUP_DIR:-/opt/jobberai/backups}"
RETENTION_DAYS="${RETENTION_DAYS:-14}"
COMPOSE_FILE="${COMPOSE_FILE:-/opt/jobberai/backend/docker-compose.yml}"
STAMP="$(date +%Y-%m-%d-%H%M%S)"
ARCHIVE="$BACKUP_DIR/jobberai-$STAMP.archive.gz"

mkdir -p "$BACKUP_DIR"

# Through the running container: Mongo publishes no host port, by design.
docker compose -f "$COMPOSE_FILE" exec -T mongo mongodump --archive --gzip > "$ARCHIVE"

echo "wrote $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"

find "$BACKUP_DIR" -name 'jobberai-*.archive.gz' -mtime +"$RETENTION_DAYS" -print -delete
