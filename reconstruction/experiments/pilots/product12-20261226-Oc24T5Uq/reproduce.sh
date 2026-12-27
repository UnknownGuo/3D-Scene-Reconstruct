#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
unset P12_BLENDER_AUDIT
run=$(mktemp -d "$P/work/rebuild.XXXXXXXX")
echo "Rebuilding in $run"
export P12_TRACE_ROOT="$run/qa/assembly"
"$V" -m unittest discover -s tests -v
(
export DRJIT_NUM_THREADS=4 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$P/src"

run_bundle() (
 set -e
 echo "start $1 $(date -Is)"
 nice -n 12 "$V" -u src/assemble.py $run/stage1 "$1" --base buildings/final4h/base --extra buildings/final4h/lod22 --objects objects/runs/final4h/out --terrain terrain/final4h/out
 local folder="$run/stage1/$1"
 nice -n 9 "$RT" -u src/check_rt.py "$folder/rt" "$folder/rt_check.json"
 nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec --python-exit-code 4 --python "$P/src/blend.py" -- "$folder"
nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec "$folder/model.blend" --python-exit-code 4 --python "$P/src/reopen.py" -- "$folder"
 echo "complete $1 $(date -Is)"
)
failed=0
for x in village_farm industrial vineyard b_block reservoir plymouth a_full;do
 set +e
 run_bundle "$x"
 a=$?
 set -e
 if [ $a -ne 0 ]; then echo "FAILED $x $a";failed=1;fi
done
nfailed=$failed
export DRJIT_NUM_THREADS=4 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$P/src"

run_bundle() (
 set -e
 echo "start $1 $(date -Is)"
 nice -n 12 "$V" -u src/assemble.py $run/stage2 "$1" --stage 2 --base buildings/final4h/base --extra buildings/final4h/lod22 --objects objects/runs/final4h/out --terrain terrain/final4h/out
 local folder="$run/stage2/$1"
 nice -n 9 "$RT" -u src/check_rt.py "$folder/rt" "$folder/rt_check.json"
 nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec --python-exit-code 4 --python "$P/src/blend.py" -- "$folder"
nice -n 10 "$BL" -b --factory-startup -t 4 --disable-autoexec "$folder/model.blend" --python-exit-code 4 --python "$P/src/reopen.py" -- "$folder"
 echo "complete $1 $(date -Is)"
)
failed=0
for x in village_farm industrial vineyard b_block reservoir plymouth a_full;do
 set +e
 run_bundle "$x"
 a=$?
 set -e
 if [ $a -ne 0 ]; then echo "FAILED $x $a";failed=1;fi
done
exit $((nfailed+failed))
)
mkdir -p $run/qa
for n in stage1 stage2; do nice -n 12 "$V" -u src/inspect_bodies.py $run/$n $run/qa/$n;done
nice -n 12 "$V" -u src/ledger.py buildings/final4h/base buildings/final4h/lod22 $run/qa --root $run
export DRJIT_NUM_THREADS=4 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$P/src"
nice -n 12 "$RT" -u src/porch.py $run inputs/village_farm_m44 terrain/final4h/out village_farm B060 $run/qa/porch.json
"$V" -u src/equivalent.py outputs/release "$run"
cmp qa/release/ledger.json "$run/qa/ledger.json"
echo "REBUILT $run"
