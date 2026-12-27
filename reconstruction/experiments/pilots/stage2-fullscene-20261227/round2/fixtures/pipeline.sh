#!/usr/bin/env bash
set -euo pipefail
export F=$(cd "$(dirname "$0")";pwd -P)
export S2=$(cd "$F/../..";pwd -P)
source "$S2/../product12-20261226-Oc24T5Uq/env.sh"
export TMPDIR="$F" MPLCONFIGDIR="$F/mpl" XDG_CACHE_HOME="$F/.cache" PYTHONPATH="$F:$S2/assets:$S2/buildings:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
cd "$F"
mode=$1; dest=$2; shift 2
"$V" -B -c 'import os,sys; from replay_fx import scope; print(scope(sys.argv[1]),"GPU disabled",os.environ["CUDA_VISIBLE_DEVICES"]=="")' "$dest"
if [[ $mode == check ]]; then exit 0; fi
if [[ $mode != build && $mode != replay ]]; then exit 2; fi
if [[ $# == 0 ]]; then set -- part00 part01 part02 part03 part12; fi
for batch in "$@"; do
    [[ $batch =~ ^part[0-9]+$ && -s pred/$batch.ok && -s pred/$batch.jsonl && -s estimates/$batch/totals.json ]] || exit 21
done
if [[ $mode == replay ]]; then
    nice -n 12 "$V" -Bu -c 'import sys;from replay_fx import *; root=scope(sys.argv[1]);root.mkdir();check_sources(root,sys.argv[2:])' "$dest" "$@"
fi
nice -n 12 "$V" -Bu deliver_fx.py "$dest" "$@"
nice -n 12 "$V" -Bu verify_fx.py "$dest"
