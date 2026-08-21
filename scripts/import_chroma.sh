#!/usr/bin/env bash
#
# Copy a local embedded ChromaDB directory into the chroma container's volume.
#
#   ./scripts/import_chroma.sh /path/to/chroma_data
#
# UNVERIFIED. This has never been run, because production was deployed empty
# by design. It rests on one assumption — that ChromaDB 1.5.6 uses the same
# on-disk layout for an embedded PersistentClient store as the server does for
# its /data directory. That holds as far as the released format goes, but it
# has not been demonstrated on this data. Treat a successful run as a
# hypothesis until get_profile_status returns the chunk counts you expect.
#
# The supported migration is simpler, and is what the runbook actually does:
# re-upload the résumé. That re-ingests through the HTTP path and doubles as
# the first proof that path works.
set -euo pipefail

SOURCE="${1:?usage: import_chroma.sh /path/to/chroma_data}"
COMPOSE_FILE="${COMPOSE_FILE:-/opt/jobberai/backend/docker-compose.yml}"

if [[ ! -d "$SOURCE" ]]; then
  echo "ERROR: $SOURCE is not a directory." >&2
  exit 1
fi

echo "==> Stopping chroma"
docker compose -f "$COMPOSE_FILE" stop chroma

# Into the stopped service's own mount, so the volume name never has to be
# spelled out and stays correct if compose's project prefix changes.
echo "==> Copying $SOURCE into the volume"
docker compose -f "$COMPOSE_FILE" cp "$SOURCE/." chroma:/data/

echo "==> Starting chroma"
docker compose -f "$COMPOSE_FILE" start chroma

echo
echo "Done. Verify before trusting it:"
echo "  docker compose -f $COMPOSE_FILE exec -T backend python -c \\"
echo "    \"from shared.vectorstore import get_profile_status; print(get_profile_status(user_id='<24-hex-id>'))\""
