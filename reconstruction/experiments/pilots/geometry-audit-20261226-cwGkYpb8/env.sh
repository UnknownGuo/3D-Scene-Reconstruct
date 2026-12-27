#!/bin/bash
set -euo pipefail
umask 077
export W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export B="$(cat "$W/meta/baseline")" UPSTREAM="$(cat "$W/meta/upstream")"
export X="$B" V="$UPSTREAM/../coarse/.venv/bin/python"
export CO="$UPSTREAM/pilots/coarse-outdoor-20261225-gEaSY6sO" CA="$UPSTREAM/pilots/coarse-auto-20261225-4RKufHUW"
source "$B/env.sh"
export MPLCONFIGDIR="$W/.mpl" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -n "${1:-}" ]]; then
  export SITE="$1" S_DIR="$B/batch/$1"
  if [[ -f "$S_DIR/job.json" ]];then
    cd "$S_DIR"
    if [[ $("$V" -c 'import json;print("local" if json.load(open("job.json"))["geometry"].startswith("runs/") else "external")') == local ]]; then
      export CORE="$CA/auto"
    fi
  fi
fi
export PYTHONPATH="$W/src:$B/src:$CORE:$MATSITE"
