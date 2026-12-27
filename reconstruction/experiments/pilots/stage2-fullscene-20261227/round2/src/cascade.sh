#!/usr/bin/env bash
# Only changes the location of working data, not the locked models or the assertions.
set -euo pipefail
cd "$RR"
s=$1; src="$RR/raw/$s"; dest="$RR/rawchain/$s/run"; export CASCADE="$dest"
[[ "$s" =~ ^[A-Za-z0-9_-]+$ ]]; [[ -s "$src/fusion.json" ]]; [[ ! -e "$dest" ]]
mkdir -p "${dest%/*}"; cp -a --reflink=auto "$src" "$dest"
export PYTHONPATH="$PIPE/outdoor:$PIPE/src/v5p:$PIPE/src/v5:$PIPE/src/rc5:$PIPE/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
cd "$PIPE/outdoor"
nice -n 12 "$V" -c 'from observation import *;root=Path(os.environ["CASCADE"]);q=Scene(root,semantic=False);survey(q)'
nice -n 12 "$HOME/data/rt_venvs/gt_seg/bin/python" -u -c 'from semantic import *;root=Path(os.environ["CASCADE"]);base=load(X/"jobs"/root.parent.name/"first/masks/binding.json");require(all(sha(P/t)==h for t,h in base["code"].items()),"changed implementation");require(all(sha(f)==h for f,h in base["weights"].items()),"changed weights");
with exclusive(root,"semantic"),gpu():predict(root)'
export CUDA_VISIBLE_DEVICES=""
nice -n 12 "$V" -c 'from votes import *;q=Scene(Path(os.environ["CASCADE"]));d,p=fuse(q);water(q,p)'
nice -n 12 "$V" -c 'from builders import *;q=Scene(Path(os.environ["CASCADE"]),check=False);out=build(q);geometry(q,out)'
"$V" -c 'from frame_scene import *;choose(Path(os.environ["CASCADE"]))'
for p in export_scene check_scene;do
 MODE=$p nice -n 12 "$BL" -b --factory-startup -t 4 --disable-autoexec --python-exit-code 4 -P "$RR/src/raw_export.py" -- "$s" run
done
cd "$RR"; export PYTHONPATH="$P/src:$P/lib"
"$V" checks/test_rawchain.py
