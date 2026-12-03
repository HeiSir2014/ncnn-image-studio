#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="$SCRIPT_DIR/server"

ROLE="${QI_ROLE:-}"
ENV_FILE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --role)
      ROLE="$2"
      shift 2
      ;;
    --env)
      ENV_FILE="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

if [[ -z "$ENV_FILE" ]]; then
  if [[ "$ROLE" == "worker" ]]; then
    ENV_FILE="$SERVER_DIR/.env.worker"
  else
    ENV_FILE="$SCRIPT_DIR/.env"
  fi
fi

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

if [[ -n "$ROLE" ]]; then
  export QI_ROLE="$ROLE"
fi

ACTIVE_ROLE="${QI_ROLE:-standalone}"

if ! command -v bun >/dev/null 2>&1; then
  echo "[studio] Error: Bun is required (>= 1.1). Install from https://bun.sh/" >&2
  exit 1
fi

cd "$SERVER_DIR"

if [[ ! -d "$SERVER_DIR/node_modules" ]]; then
  echo "[studio] Installing server dependencies..."
  bun install
fi

if [[ "$ACTIVE_ROLE" != "gateway" ]]; then
  case "$(uname -s)" in
    Darwin) LIB_NAME="libqwenimage_c.dylib" ;;
    *)      LIB_NAME="libqwenimage_c.so" ;;
  esac

  HAS_ADDON=0
  HAS_LIB=0
  HAS_MODEL=0
  [[ -f "$SERVER_DIR/native/qwenimage_native.node" ]] && HAS_ADDON=1
  [[ -f "$SCRIPT_DIR/bin/$LIB_NAME" || -f "$SCRIPT_DIR/qwenimage-ncnn-vulkan/build/$LIB_NAME" ]] && HAS_LIB=1
  [[ -f "$SCRIPT_DIR/models/qwenimage21-q4-base-4step/transformer/blocks.ncnn.bin" || -f "$SCRIPT_DIR/models/qwenimage21-q4-turbo/transformer/blocks.ncnn.bin" ]] && HAS_MODEL=1

  if [[ "$HAS_ADDON" -eq 0 || "$HAS_LIB" -eq 0 || "$HAS_MODEL" -eq 0 ]]; then
    echo "[studio] Missing prebuilt binaries or models. Running 'bun run setup --role $ACTIVE_ROLE'..."
    bun run setup -- --role "$ACTIVE_ROLE"
  fi
fi

echo "[studio] Starting ncnn-image-studio (role=$ACTIVE_ROLE)..."
exec bun run src/index.ts
