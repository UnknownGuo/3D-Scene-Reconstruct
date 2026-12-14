#!/bin/bash
# R5-A5: checked step runner; refuses stale output and missing dependencies.
set -euo pipefail

run_checked() {
  local name="$1" out="$2"; shift 2
  if [ -e "$out" ]; then
    echo "REFUSE $name: output already exists: $out" >&2
    return 20
  fi
  local exe="$1"
  if ! command -v "$exe" >/dev/null 2>&1; then
    echo "MISSING $name: dependency not found: $exe" >&2
    return 127
  fi
  "$@"
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "FAIL $name: exit $rc" >&2
    return "$rc"
  fi
  if [ ! -s "$out" ]; then
    echo "FAIL $name: missing/empty artifact: $out" >&2
    return 30
  fi
  echo "PASS $name: $out"
}

main() {
  local tmp; tmp="$(mktemp -d)"
  trap "rm -rf '$tmp'" EXIT
  run_checked ok "$tmp/out.txt" bash -c 'echo data > "$1"' _ "$tmp/out.txt"
  set +e
  run_checked stale "$tmp/out.txt" bash -c 'echo data > "$1"' _ "$tmp/out.txt"; r1=$?
  run_checked nope "$tmp/no.txt" definitely_missing_command; r2=$?
  run_checked fail "$tmp/fail.txt" bash -c 'exit 7'; r3=$?
  set -e
  [ "$r1" -eq 20 ]; [ "$r2" -eq 127 ]; [ "$r3" -eq 7 ]
  echo "ALL NEGATIVE TESTS PASS (stale=$r1 missing=$r2 upstream=$r3)"
}

main "$@"
