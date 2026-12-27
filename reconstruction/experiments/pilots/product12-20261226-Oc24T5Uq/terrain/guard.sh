#!/bin/bash
set -euo pipefail
export GUARDED=1 REFINEMENT_FOLDER=${REFINEMENT_FOLDER:-v4guard}
bash build.sh refine.py "$@"
bash build.sh linecheck.py "$@"
