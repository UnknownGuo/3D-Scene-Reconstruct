#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export ARCH=$PWD BASE=$(realpath ../..)
source "$BASE/../product12-20261226-Oc24T5Uq/env.sh"
export TMPDIR="$ARCH" MPLCONFIGDIR="$ARCH" OPENCV_FOR_THREADS_NUM=1 OPENCV_OPENCL_RUNTIME=disabled
export PYTHONPATH="$ARCH:$PYTHONPATH"
job=$1; shift
log="$HOME/logs/$job"
[[ $job == arch2_* && ! -e "$log.log" ]] || exit 70
trap 'status=$?; printf "%d\n" "$status" > "$log.exit"' EXIT
/usr/bin/time -v "$V" -u "$@" 2>&1 | tee "$log.log"
