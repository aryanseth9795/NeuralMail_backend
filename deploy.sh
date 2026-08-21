#!/usr/bin/env bash
#
# Deploy JobberAI. Run from /opt/jobberai/backend on the VM.
#
#   ./deploy.sh
#
# Pulls prod in both repos, rebuilds, restarts, prunes. Safe to re-run.
set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$(cd "$BACKEND_DIR/../frontend" && pwd)"
ENV_FILE="$BACKEND_DIR/.env.prod"

cd "$BACKEND_DIR"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: $ENV_FILE is missing. Copy .env.prod.example and fill it in." >&2
  exit 1
fi

# PUBLIC_BASE_URL is the frontend's build arg. Empty means lib/config.ts falls
# back to http://localhost:8000 and the deployed UI talks to nobody, so catch
# it here rather than after a five-minute build.
if ! grep -qE '^PUBLIC_BASE_URL=\S' "$ENV_FILE"; then
  echo "ERROR: PUBLIC_BASE_URL is unset or empty in $ENV_FILE." >&2
  exit 1
fi

# Compose substitutes ${...} from `.env`, not from .env.prod -- `--env-file`
# only applies to the command that passes it, and deploy.sh is the only thing
# that does. So a hand-run `docker compose logs` or `docker compose --profile
# test run backend-test` sees no PUBLIC_BASE_URL at all. Before the compose
# file made that variable required, it substituted an empty string silently.
# One symlink makes every bare compose command behave like this script.
if [[ ! -e "$BACKEND_DIR/.env" ]]; then
  ln -s .env.prod "$BACKEND_DIR/.env"
  echo "==> Linked .env -> .env.prod (so bare 'docker compose' commands resolve)"
fi

echo "==> Pulling prod"
for repo in "$BACKEND_DIR" "$FRONTEND_DIR"; do
  git -C "$repo" fetch origin prod
  git -C "$repo" checkout prod
  git -C "$repo" pull --ff-only origin prod
done

echo "==> Building"
# --pull so a rebuild picks up base-image security updates rather than sitting
# on a cached python:3.13-slim forever.
docker compose --env-file "$ENV_FILE" build --pull

echo "==> Starting"
docker compose --env-file "$ENV_FILE" up -d --remove-orphans

echo "==> Waiting for the backend"
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8101/api/health >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

curl -fsS http://127.0.0.1:8101/api/health || {
  echo >&2
  echo "ERROR: backend did not come up. Try: docker compose logs backend" >&2
  exit 1
}
echo

echo "==> Pruning dangling images"
docker image prune -f

docker compose --env-file "$ENV_FILE" ps
