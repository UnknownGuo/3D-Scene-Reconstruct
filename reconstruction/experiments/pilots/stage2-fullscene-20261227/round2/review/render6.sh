set -euo pipefail
exec 9>"$RR/checks/optix.lock";flock -n 9
export OPTIX_CACHE_PATH="$RR/checks/optix_cache" CUDA_CACHE_PATH="$RR/checks/cuda_cache"
DRY6=dry6b "$V" review/test_drape6.py
for site in "$@";do
 test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 10000 || exit 92; export CUDA_VISIBLE_DEVICES=0;  "$BL" -b --factory-startup -t 2 --disable-autoexec "assembled_d5/$site/model.blend" --python-exit-code 4 -P review/optix6.py -- private/clean5 cut6 --cycles-device OPTIX
done
"$V" review/test_change6.py
