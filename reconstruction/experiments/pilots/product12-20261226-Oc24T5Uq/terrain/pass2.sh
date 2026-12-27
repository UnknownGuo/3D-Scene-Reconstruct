#!/bin/bash
set -euo pipefail
export INPUT_FOLDER=v4safe INPUT_RAYS=clear4 REFINEMENT_FOLDER=v4b
bash build.sh refine.py "$@"
bash build.sh linecheck.py "$@"
