#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="$SCRIPT_DIR/server"
ENV_FILE="$SERVER_DIR/.env.worker"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

export QI_ROLE="${QI_ROLE:-worker}"

if [[ -z "${QI_GATEWAY_URL:-}" ]]; then
  echo "[worker] Error: QI_GATEWAY_URL is not set. Configure it in server/.env.worker (e.g. QI_GATEWAY_URL=wss://your-gateway.example.com/ws/worker)." >&2
  exit 1
fi

cd "$SERVER_DIR"
echo "[worker] Connecting to ${QI_GATEWAY_URL} as ${QI_WORKER_ID:-$(hostname)}..."
exec bun run src/index.ts
