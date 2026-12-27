#!/bin/bash
set -euo pipefail
umask 077
for i in $(seq 1 150); do
  if test -s agent/decisions.json && jq -e '.cases | length == 6' agent/decisions.json >/dev/null; then
    exec bash finish_run.sh
  fi
  sleep 5
done
exit 124
