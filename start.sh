#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# 1-command cross-OS launcher for APEX-FMM (macOS / Linux, 0% Docker: status|verify|bench|ablation).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

CMD="${1:-verify}"
shift || true

if [[ ! -d "$ROOT/.venv" ]]; then
  uv venv --python 3.12 "$ROOT/.venv"
  uv pip install --python "$ROOT/.venv/bin/python" maturin numpy torch sympy pytest
  (cd "$ROOT" && VIRTUAL_ENV="$ROOT/.venv" "$ROOT/.venv/bin/maturin" develop --release)
fi

exec "$ROOT/.venv/bin/apex-fmm" "$CMD" "$@"
