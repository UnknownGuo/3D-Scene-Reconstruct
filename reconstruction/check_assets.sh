#!/usr/bin/env bash
# Offline checks for a full coarse run. Never downloads weights or opens flight imagery.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source pipeline/outdoor/runtime.sh
command -v "$COL" >/dev/null
command -v "$BL" >/dev/null
command -v import >/dev/null
cd "$P"
"$V" - <<'PY'
from coreio import P, load, sha, require
import numpy as np
import pycolmap
lib = P / "assets/vehicles"
choices = load(lib / "library.json")["choices"]
require(choices, "No vehicle prototypes")
for key, cfg in choices.items():
    p = lib / (key + ".npz")
    require(p.is_file(), f"Missing local template {p.name}. See reconstruction/README.md.")
    require(sha(p) == cfg["sha256"], "Vehicle asset mismatch: " + key)
    with np.load(p, allow_pickle=False) as m:
        require({"v","f","contacts","rgb","names"}.issubset(m.files), key)
        require(np.isfinite(m["contacts"]).all() and np.isfinite(m["v"]).all(), key)
print("Verified", len(choices), "vehicle templates, pycolmap", pycolmap.__version__)
PY
"$GP" - <<'PY'
import torch
from pathlib import Path
import hashlib
from huggingface_hub import snapshot_download
import t07_semantics as t
from aux import WEIGHTS

def require(condition, message):
    if not condition:
        raise RuntimeError(message)
require(torch.cuda.is_available(), "CUDA unavailable for segmentation")
require(Path(t.SAM_CKPT).is_file(), "Set RECON_SAM2 to the SAM 2.1 large checkpoint")
cache = Path(snapshot_download("IDEA-Research/grounding-dino-base", local_files_only=True))
require(any(cache.glob("*.safetensors")) or any(cache.glob("*.bin")), "Missing Grounding DINO weights")
for filename in ["config.json","preprocessor_config.json","model.safetensors"]:
    require((WEIGHTS / filename).is_file(), "Missing SegFormer file " + filename)
with (WEIGHTS / "model.safetensors").open("rb") as f:
    require(hashlib.file_digest(f,"sha256").hexdigest() ==
            "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9", "ADE checksum mismatch")
print("CUDA available, segmentation imports and local assets checked")
PY
