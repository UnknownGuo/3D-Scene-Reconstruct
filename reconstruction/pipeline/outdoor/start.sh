#!/bin/bash
set -euo pipefail
umask 077
source "$(dirname "$0")/runtime.sh"
cd "$X"
job=$1; shift
[[ $job =~ ^[a-zA-Z0-9_-]+$ ]] || exit 41
mkdir -p logs
test ! -f "logs/$job.exit" || exit 42
exec >"logs/$job.log" 2>&1
date
trap 'exitstatus=$?; date; echo "$exitstatus" > "logs/$job.exit"' EXIT
"$@"
