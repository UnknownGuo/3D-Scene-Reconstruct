export C="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$C/session.sh"
export V=$C/v2 Z=$C/review/whole-v1
export M="${RECON_DENSE:-$C/private/dense}"
export GATE_CONFIG="$M/inputs/segmentation_config.yaml"
export PYTHONPATH=$V/src:$C/src PYTHONDONTWRITEBYTECODE=1
export GP="${RECON_SEG_PYTHON:-$(command -v python3)}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export COARSE_RASTER=$C/work/tri.so SCENE_CONFIG="${SCENE_CONFIG:-$C/configs/area_A.json}"
export SCENE_WORK=$V/work SCENE_OUT=$V/products SCENE_PUBLIC=$V/public
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export VALPY=$V/eval:$V/src:$C/src:$Z/src
