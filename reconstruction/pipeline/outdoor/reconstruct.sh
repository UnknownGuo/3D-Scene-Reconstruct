#!/bin/bash
set -euo pipefail
umask 077
X=$(cd "$(dirname "$0")" && pwd)
P=$(dirname "$X")
source "$(dirname "$0")/runtime.sh"
exec "$V" -u "$X/workflow.py" "$@"
