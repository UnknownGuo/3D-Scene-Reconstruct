set -euo pipefail
exec 9>"$RR/checks/optix.lock";flock -n 9
export OPTIX_CACHE_PATH="$RR/checks/optix_cache" CUDA_CACHE_PATH="$RR/checks/cuda_cache";mkdir -p "$OPTIX_CACHE_PATH" "$CUDA_CACHE_PATH"
for site in "$@";do
 for group in clean5 clean_attach5;do
  cards=private/$group; "$V" -c 'from core import *;import sys;sys.exit(0 if sys.argv[2] in {x["site"]for x in load(Path(sys.argv[1],"registry.json"))}else 1)' "$cards" "$site" || continue
  for layer in before after;do
   if [[ $layer = before ]];then src=../integrated;else src=assembled_d5;test -s "$src/$site/proof.json";fi
   test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 10000 || exit 92; export CUDA_VISIBLE_DEVICES=0;
   "$BL" -b --factory-startup -t 2 --disable-autoexec "$src/$site/model.blend" --python-exit-code 4 -P review/optix5.py -- "$cards" "$layer" --cycles-device OPTIX
  done
 done
done
