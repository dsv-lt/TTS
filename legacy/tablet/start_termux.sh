#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock || true
fi

cd "${PROJECT_DIR}"

export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

if [ "${1:-}" = "silero" ]; then
  SPEAKER="${2:-eugene}"
  exec python3 tablet/tts_server.py \
    --engine silero \
    --speaker "${SPEAKER}" \
    --lower-memory \
    --dict-dir arknights_dict \
    --host 127.0.0.1 \
    --port 5000
fi

MODEL_PATH="${1:-models/vampirum_ru.onnx}"
RUACCENT_MODEL="${RUACCENT_MODEL:-tiny2.1}"

exec python3 tablet/tts_server.py \
  --engine piper \
  --model "${MODEL_PATH}" \
  --dict-dir arknights_dict \
  --host 127.0.0.1 \
  --port 5000 \
  --threads 4 \
  --ruaccent-model "${RUACCENT_MODEL}"
