#!/usr/bin/env bash
# Run the full CLI in a new output directory without relying on the SSH session.
set -euo pipefail
umask 077
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
for arg in "$@"; do
    case "$arg" in
        -h|--help) exec "$ROOT/run.sh" --help ;;
        --out|--out=*) echo "start.sh creates the output directory. Use run.sh for --out." >&2; exit 2 ;;
    esac
done
command -v tmux >/dev/null
tmux list-sessions > /dev/null 2>&1 || true
parent=${REPLAYS:-"$ROOT/replays"}
mkdir -p -- "$parent"
parent=$(cd "$parent" && pwd)
dest=$(mktemp -d "$parent/auto.XXXXXXXX")
name="coarse-${dest##*.}"
tmux new-session -d -s "$name" -c "$PWD" env \
    "UPSTREAM=$UPSTREAM" "PY=$PY" "BLENDER=$BLENDER" "SIONNA_PY=$SIONNA_PY" \
    "DRJIT_LIBLLVM_PATH=${DRJIT_LIBLLVM_PATH-}" "PATH=$PATH" \
    bash -c '
        umask 077
        dest=$1
        shift
        "$@" --out "$dest/out" > "$dest/run.log" 2>&1
        status=$?
        printf "%d\n" "$status" > "$dest/exit-code"
        exit "$status"
    ' replay "$dest" "$ROOT/run.sh" "$@"
printf 'tmux session  %s\nlog           %s/run.log\noutput        %s/out\nsuccess       %s/out/COMPLETE.json\n' "$name" "$dest" "$dest" "$dest"
