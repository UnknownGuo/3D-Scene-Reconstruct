#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$HERE/../.." && pwd)"
kind="${1:?usage: run_dense_checked.sh roof15|roofsouth25}"; shift
case "$kind" in roof15) tag=roof15; mesh=meshed-roof15.ply ;; roofsouth25) tag=roofsouth25; mesh=meshed-roofsouth25.ply ;; *) echo "invalid run kind: $kind" >&2; exit 64 ;; esac
W="${R5_W:-$ROOT/runs/r5/${tag}_2048}"
A="${R5_A:-/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1/A_images}"
S="${R5_S:-/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1/outA_prior/0}"
L="${R5_LIST:-$ROOT/reports/audit_20261214_r4/T15_geometry_diagnosis/${tag}_images.txt}"
LOG="${R5_LOG:-$ROOT/runs/r5/logs/${tag}_run.log}"
PY="${R5_PYTHON:-/home/guo/data/rt_venvs/gt_seg/bin/python}"
mkdir -p "$(dirname "$LOG")"; exec > >(tee -a "$LOG") 2>&1
trap 'rc=$?; echo "FAIL $(date -Is) exit=$rc command=$BASH_COMMAND"; exit "$rc"' ERR
echo "START $kind $(date -Is)"
# Preflight dependencies and source identity before making the new workspace.
if [[ -n "${R5_COLMAP_ENV:-}" ]]; then source "$R5_COLMAP_ENV"; fi
command -v colmap >/dev/null || { echo "MISSING colmap dependency"; exit 127; }
[[ -x "$PY" ]] || { echo "MISSING Python dependency: $PY"; exit 127; }
PYTHONPATH="$ROOT/pipeline${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c 'from mesh_io import load_mesh' || { echo "MISSING mesh_io dependency"; exit 127; }
[[ ! -e "$W" ]] || { echo "REFUSE stale workspace: $W"; exit 20; }
[[ -d "$A" && -d "$S" && -s "$L" ]] || { echo "MISSING source/model/list"; exit 127; }
selected=()
while IFS= read -r image || [[ -n "$image" ]]; do
  [[ -n "$image" ]] || continue
  [[ "$image" != /* && "$image" != *..* && -s "$A/$image" ]] || { echo "INVALID selected source image: $image"; exit 21; }
  selected+=("$image")
done < "$L"
((${#selected[@]} > 0)) || { echo "EMPTY selected image list"; exit 21; }
[[ $(printf '%s\n' "${selected[@]}" | sort -u | wc -l) -eq ${#selected[@]} ]] || { echo "DUPLICATE selected image"; exit 21; }
record_step() {
  local kind="$1" label="$2" rc=0
  shift 2
  printf '%s start=%s name=%s argv=' "$kind" "$(date -Is)" "$label"
  printf '%q ' "$@"
  echo
  "$@" || rc=$?
  echo "$kind end=$(date -Is) name=$label exit=$rc"
  return "$rc"
}
run() { record_step COMMAND "$@"; }
check() { record_step CHECK "$@"; }
check source_dirs test -d "$A"
check model_dir test -d "$S"
run image_undistorter colmap image_undistorter --image_path "$A" --input_path "$S" --output_path "$W" --image_list_path "$L" --max_image_size 2048 --output_type COLMAP
check model_artifacts test -s "$W/sparse/images.bin"
check camera_artifacts test -s "$W/sparse/cameras.bin"
check images_dir test -d "$W/images"
for image in "${selected[@]}"; do check "undistorted_image:$image" test -s "$W/images/$image"; done
mkdir -p "$W/stereo/depth_maps" "$W/stereo/normal_maps"
# W is new. Undistorter may have made patch-match.cfg; replace with frozen selection.
run patch_match_cfg "$PY" - "$W/stereo/patch-match.cfg" "${selected[@]}" <<'PYCFG'
import sys
path, *names = sys.argv[1:]
with open(path, "w", encoding="utf-8") as f:
    for n in names: f.write(n + "\n" + ", ".join(m for m in names if m != n) + "\n")
PYCFG
run fusion_cfg "$PY" - "$W/stereo/fusion.cfg" "${selected[@]}" <<'PYFUSION'
import sys
path, *names = sys.argv[1:]
with open(path, "w", encoding="utf-8") as f: f.write("\n".join(names) + "\n")
if open(path, encoding="utf-8").read().splitlines() != names: raise SystemExit("fusion.cfg/list mismatch")
PYFUSION
run patch_match_stereo colmap patch_match_stereo --workspace_path "$W" --workspace_format COLMAP --PatchMatchStereo.geom_consistency 1 --PatchMatchStereo.max_image_size 2048 --PatchMatchStereo.gpu_index 0
for image in "${selected[@]}"; do check "geometric_depth:$image" test -s "$W/stereo/depth_maps/$image.geometric.bin"; check "geometric_normal:$image" test -s "$W/stereo/normal_maps/$image.geometric.bin"; done
run stereo_fusion colmap stereo_fusion --workspace_path "$W" --workspace_format COLMAP --input_type geometric --output_path "$W/fused.ply" --StereoFusion.max_image_size 2048
run validate_fused_ply env "PYTHONPATH=$ROOT/pipeline" "$PY" - "$W/fused.ply" <<'PYPLY'
import os
import sys
import numpy as np
from mesh_io import _header, _vertex_dtype

with open(sys.argv[1], "rb") as f:
    fmt, elements = _header(f)
    if not elements or elements[0]["name"] != "vertex" or elements[0]["count"] <= 0:
        raise SystemExit("fusion has zero/unknown vertices")
    if f.tell() == os.fstat(f.fileno()).st_size:
        raise SystemExit("fusion PLY has header only/no vertex payload")
    count = elements[0]["count"]
    dtype = _vertex_dtype(elements[0]["props"], ">" if fmt == "binary_big_endian" else "<")
    if not {"x", "y", "z"}.issubset(dtype.names):
        raise SystemExit("missing vertex coordinates")
    if fmt == "ascii":
        indices = [dtype.names.index(axis) for axis in "xyz"]
        for _ in range(count):
            fields = f.readline().split()
            if len(fields) != len(dtype.names) or not all(np.isfinite(float(fields[i])) for i in indices):
                raise SystemExit("invalid vertex payload")
    else:
        while count:
            size = min(count, 100000)
            block = np.fromfile(f, dtype=dtype, count=size)
            if len(block) != size or not all(np.isfinite(block[k]).all() for k in "xyz"):
                raise SystemExit("invalid vertex payload")
            count -= size
PYPLY
run poisson_mesher colmap poisson_mesher --input_path "$W/fused.ply" --output_path "$W/$mesh" --PoissonMeshing.trim 10
check mesh_artifact test -s "$W/$mesh"
run validate_mesh env "PYTHONPATH=$ROOT/pipeline${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$W/$mesh" <<'PYMESH'
import sys
from mesh_io import load_mesh
m = load_mesh(sys.argv[1])
if not len(m["faces"]): raise SystemExit("mesh has no faces")
PYMESH
echo "PASS $kind $(date -Is)"
