#!/usr/bin/env bash
# One foreground step in tmux. Interrupted workers must never produce an OK receipt.
set -euo pipefail
umask 077
source "$(dirname "$0")/runtime.sh"
cd "$X"
job=$1; shift
[[ $job =~ ^[a-zA-Z0-9_-]+$ && $# -gt 0 ]] || exit 41
mkdir -p logs
test ! -e "logs/$job.exit" && test ! -e "logs/$job.log" || exit 42
set -o noclobber
exec >"logs/$job.log" 2>&1
date
complete=0
receipt(){
  status=$?
  trap - EXIT TERM INT HUP
  if [[ $complete != 1 && $status == 0 ]];then status=130;fi
  date
  printf '%s\n' "$status" > "logs/$job.exit.tmp.$$"
  mv -n "logs/$job.exit.tmp.$$" "logs/$job.exit"
  exit "$status"
}
trap receipt EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
"$@"
complete=1
