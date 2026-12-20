#!/bin/bash
# Current anonymous-flight entry point.
set -euo pipefail
umask 077
source "$(dirname "$0")/runtime.sh"
exec "$V" -u "$X/integrated.py" "$@"
