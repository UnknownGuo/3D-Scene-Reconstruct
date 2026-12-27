set -euo pipefail
cd "$RR"
LIB=${1:-trees/library}
mkdir -p "$LIB"
cp -n ../assets/library/tree_small_02.crown.{json,npz} "$LIB/"
for spec in island_tree_01:.165 island_tree_02:.152 jacaranda_tree:.84; do
 name=${spec%:*}; pitch=${spec#*:}; slot=trees/cache/$name/blend/1k
 python3 -B ../assets/polyhaven_cache.py fetch "$name" --format blend --cache trees/cache --offline
 if [[ ! -e "$LIB/$name.raw.npz" ]]; then
 "$BL" -b -t 2 --factory-startup --disable-autoexec "$slot/${name}_1k.blend" --python-exit-code 4 -P ../assets/extract_tree.py -- "${name}_LOD1" "$LIB/$name.raw.npz"
 fi
 "$V" ../assets/crown_proxy.py "$LIB/$name.raw.npz" "$slot/asset-lock.json" "$LIB/$name.crown.npz" --pitch "$pitch"
done
TREES="$LIB" "$V" checks/test_trees.py
