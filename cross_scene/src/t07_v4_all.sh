#!/bin/bash
set -euo pipefail
cd "${RECON_PIPELINE:-$HOME/data3/3D-Reconstruction/pipeline}"
mkdir -p "$HOME/logs"
export HF_HOME="${HF_HOME:-$HOME/data/.cache_pool/huggingface}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Keep the existing launch rows unchanged while allowing spaces in the interpreter path.
run_segmenter() {
  "${RECON_SEG_PYTHON:-$HOME/data/rt_venvs/gt_seg/bin/python}" "$@"
}
GP=run_segmenter
$GP src/t07_semantics.py village_farm runs/village_farm/t06_r1/dense/images runs/village_farm/t07_r4/seg 2>&1 | tee -a ~/logs/t07v4_farm.log | tail -2
$GP src/t07_semantics.py reservoir runs/reservoir/t06_r1/from5090/images runs/reservoir/t07_r4/seg 2>&1 | tee -a ~/logs/t07v4_res.log | tail -2
$GP src/t07_semantics.py b_block runs/b_block/t06_r1/from5090/images runs/b_block/t07_r4/seg 2>&1 | tee -a ~/logs/t07v4_b.log | tail -2
echo T07V4_ALL_DONE
