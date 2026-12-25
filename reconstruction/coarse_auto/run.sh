#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
export PYTHONHASHSEED=0
exec "$PY" -u "$ROOT/tools/run.py" "$@"
