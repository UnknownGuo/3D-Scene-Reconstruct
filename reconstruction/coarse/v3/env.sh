source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)/v2/env.sh"
export X="$C/v3" SCENE_WORK="$C/v3/work" SCENE_OUT="$C/v3/products" SCENE_PUBLIC="$C/v3/public"
export PYTHONPATH="$X/src:$PYTHONPATH" CUDA_VISIBLE_DEVICES=""
cd "$X"
