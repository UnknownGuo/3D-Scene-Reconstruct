#!/usr/bin/env bash
set -eo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
tag=${1:-}
job=axis2_${tag}
cd "$here"
if [[ ! $tag =~ ^[A-Za-z0-9_][A-Za-z0-9_-]{0,45}$ || -e $tag || -e $job.exit || -e $HOME/logs/$job.log && ${2:-} != --worker ]]; then
    printf '%s\n' 'Supply a fresh output tag inside axis/' >&2; exit 20
fi
if [[ ${2:-} != --worker ]]; then
    tmux ls || :
    mkdir -p "$HOME/logs"
    tmux new-session -d -s "$job" -- bash "$here/run.sh" "$tag" --worker
    printf 'job=%s log=%s/logs/%s.log exit=%s/%s.exit\n' "$job" "$HOME" "$job" "$here" "$job"
    exit 0
fi
trap 'rc=$?; printf "%s\n" "$rc" > "$here/$job.exit"' EXIT
(
    set -euo pipefail
    source "$here/../../../product12-20261226-Oc24T5Uq/env.sh"
    export MPLCONFIGDIR="$here/mpl" TMPDIR="$here/tmp" OPENCV_FOR_THREADS_NUM=1 CUDA_VISIBLE_DEVICES=''
    mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
    sha256sum axis.py release.py run.sh ../checks/cgal
    /usr/bin/time -f 'rss_kb=%M elapsed=%e' "$V" -B -u release.py "$tag"
    test -s "$tag/summary.json"
) 2>&1 | tee "$HOME/logs/$job.log"
