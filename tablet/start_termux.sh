#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock || true
fi

cd "${PROJECT_DIR}"

MODEL_PATH="${1:-models/vampirum_ru.onnx}"
RUACCENT_MODEL="${RUACCENT_MODEL:-tiny2.1}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

exec python3 tablet/tts_server.py \
  --model "${MODEL_PATH}" \
  --dict-dir arknights_dict \
  --host 127.0.0.1 \
  --port 5000 \
  --threads 4 \
  --ruaccent-model "${RUACCENT_MODEL}"
