#!/bin/bash
set -euo pipefail
export INPUT_FOLDER=v4e INPUT_RAYS=clear4e REFINEMENT_FOLDER=${REFINEMENT_FOLDER:-v4f} GUARDED=1 FOCUSED=1
bash build.sh refine.py "$@"
bash build.sh linecheck.py "$@"
