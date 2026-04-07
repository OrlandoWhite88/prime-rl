#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -z "${CEREBRAS_API_KEY:-}" ]]; then
  echo "CEREBRAS_API_KEY must be set" >&2
  exit 1
fi

RUN_TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="outputs/hts_first_error_${RUN_TS}"
LOG_FILE="${OUT_DIR}/nohup-launch.log"

mkdir -p "$OUT_DIR"

if [[ -z "${PRIME_RL_HTS_ENV_ROOT:-}" ]] && [[ -d "${ROOT_DIR}/../uni" ]]; then
  export PRIME_RL_HTS_ENV_ROOT="${ROOT_DIR}/../uni"
fi

echo "Launching detached run into ${OUT_DIR}"
echo "Log: ${LOG_FILE}"

setsid nohup uv run rl @ configs/hts_classification/first_error_branch.toml --output-dir "$OUT_DIR" \
  >"$LOG_FILE" 2>&1 < /dev/null &

echo "PID: $!"
