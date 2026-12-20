set -eu
python -u closure/src/solve.py
SCENE_WORK="$X/closure/model" SCENE_OUT="$X/closure/products09" python "$V/src/audit.py"
export SCENE_WORK="$X/closure/work" SCENE_OUT="$X/closure/products" SCENE_PUBLIC="$X/closure/public"
python "$C/src/structure.py"
python -u closure/src/exact.py
