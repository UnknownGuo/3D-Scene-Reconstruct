#!/bin/bash
# General survey entry point.
set -euo pipefail
umask 077
source "$(dirname "$0")/runtime.sh"
exec "$V" -u "$X/runner.py" "$@"
