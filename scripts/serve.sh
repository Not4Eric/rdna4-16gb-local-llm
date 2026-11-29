#!/usr/bin/env bash
# serve.sh [qwen38-27b|inkling2-mini|inkling2-mini-fast] -- start the model-specific llama-server binary in the background.
set -euo pipefail

TARGET="${1:-}"
[[ -n "$TARGET" ]] || { echo "Usage: $0 {qwen38-27b|inkling2-mini|inkling2-mini-fast}" >&2; exit 1; }

REPO_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-$REPO_ROOT/models}"
HOST="${HOST:-127.0.0.1}"

exec 9>"$REPO_ROOT/.gpu.lock"
flock -n 9 || { echo "GPU lock held (another launch active)" >&2; exit 2; }

"$REPO_ROOT/scripts/stop.sh"
mkdir -p "$REPO_ROOT/logs"

EXTRA_ARGS=()
case "$TARGET" in
  qwen38-27b)
    PORT="${QWEN_PORT:-8081}"
    ALIAS="qwen38-27b"
    BIN="${QWEN_SERVER_BIN:-${LLAMA_SERVER_BIN:-$REPO_ROOT/bin/llama-server-qwen}}"
    MODEL="${QWEN_MODEL:-$MODELS_DIR/Swift-1.5-Qwen3.8-27B-heretic-GSQ-RCO-IQ3_S-mtp1.gguf}"
    if [[ ! -f "$MODEL" && -f "$MODELS_DIR/Swift-1.5-Qwen3.8-27B-heretic-GSQ-RCO-IQ3_S-mtp.gguf" ]]; then
      MODEL="$MODELS_DIR/Swift-1.5-Qwen3.8-27B-heretic-GSQ-RCO-IQ3_S-mtp.gguf"
    fi
    ARGS_FILE="$REPO_ROOT/configs/qwen38-27b.args"
    ENV_FILE="$REPO_ROOT/configs/qwen38-27b.env"
    ;;
  inkling2-mini)
    PORT="${INKLING_PORT:-8082}"
    ALIAS="inkling2-mini"
    BIN="${INKLING_SERVER_BIN:-${LLAMA_SERVER_BIN:-$REPO_ROOT/bin/llama-server-inkling}}"
    MODEL="${INKLING_MODEL:-$MODELS_DIR/Inkling-2-Mini-Unbound-v3-IQ3_M.gguf}"
    if [[ ! -f "$MODEL" && -f "$MODELS_DIR/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" ]]; then
      MODEL="$MODELS_DIR/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
    fi
    DRAFT="${INKLING_DRAFT_MODEL:-$MODELS_DIR/dspark-Inkling-2-Mini-Q8_0-ista.gguf}"
    [[ -f "$DRAFT" ]] || { echo "DSpark draft model not found: $DRAFT" >&2; exit 1; }
    EXTRA_ARGS=(-md "$DRAFT")
    if [[ -n "${INKLING_LORA:-}" ]]; then
      EXTRA_ARGS+=(--lora "$INKLING_LORA")
    fi
    ARGS_FILE="$REPO_ROOT/configs/inkling2-mini.args"
    ENV_FILE="$REPO_ROOT/configs/inkling2-mini.env"
    ;;
  inkling2-mini-fast)
    PORT="${INKLING_FAST_PORT:-8083}"
    ALIAS="inkling2-mini-fast"
    BIN="${INKLING_SERVER_BIN:-${LLAMA_SERVER_BIN:-$REPO_ROOT/bin/llama-server-inkling}}"
    MODEL="${INKLING_FAST_MODEL:-$MODELS_DIR/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf}"
    DRAFT="${INKLING_DRAFT_MODEL:-$MODELS_DIR/dspark-Inkling-2-Mini-Q8_0-ista.gguf}"
    [[ -f "$DRAFT" ]] || { echo "DSpark draft model not found: $DRAFT" >&2; exit 1; }
    EXTRA_ARGS=(-md "$DRAFT")
    LORA="${INKLING_LORA:-${INKLING_FAST_LORA:-$MODELS_DIR/Inkling-2-Mini-Unbound-v2.1-LoRA-r16.gguf}}"
    if [[ -n "$LORA" && "$LORA" != "none" ]]; then
      EXTRA_ARGS+=(--lora "$LORA")
    fi
    ARGS_FILE="$REPO_ROOT/configs/inkling2-mini-fast.args"
    ENV_FILE="$REPO_ROOT/configs/inkling2-mini.env"
    ;;
  *)
    echo "Unknown target: $TARGET (expected qwen38-27b, inkling2-mini, or inkling2-mini-fast)" >&2
    exit 1
    ;;
esac

[[ -x "$BIN" ]] || { echo "llama-server binary not found or not executable: $BIN (run scripts/build-*-engine.sh first)" >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "Model file not found: $MODEL" >&2; exit 1; }
mapfile -t ARGS < "$ARGS_FILE"

unset LD_LIBRARY_PATH || true
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

for i in $(seq 1 30); do ss -ltn 2>/dev/null | grep -q ":$PORT " || break; sleep 1; done

setsid nohup "$BIN" \
  -m "$MODEL" \
  --host "$HOST" --port "$PORT" -a "$ALIAS" --jinja \
  "${EXTRA_ARGS[@]}" \
  "${ARGS[@]}" > "$REPO_ROOT/logs/$TARGET.log" 2>&1 < /dev/null 9>&- &

echo "started $TARGET on http://$HOST:$PORT (pid $!, log: $REPO_ROOT/logs/$TARGET.log)"
