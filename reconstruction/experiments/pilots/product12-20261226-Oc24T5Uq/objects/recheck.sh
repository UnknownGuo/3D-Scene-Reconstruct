#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
"$V" -B -u recheck.py "$@"
