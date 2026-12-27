#!/usr/bin/env bash
set -euo pipefail
umask 077
base="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source_root="$HOME/data3/3D-Reconstruction/pipeline/pilots/product12-20261226-Oc24T5Uq"
out="$base/$1"
shift
source "$source_root/env.sh"
unset PYTHONPATH
export STAGE2_RT_MODULES="$source_root/src"
export BLENDER_USER_CONFIG="$base/blender-config"
if (($#)); then sites=("$@"); else read -ra sites <<< "$SITES"; fi
for site in "${sites[@]}"; do
    input="$source_root/revision2/takeover_r5/release/extracted/$site/stage2"
    folder="$out/$site"
    mkdir -p "$out"
    mkdir "$folder"
    expected="$(awk -v site="$site" '$2 == site {print $1}' "$base/frozen.sha256")"
    printf '%s  %s\n' "$expected" "$input/model.blend" | sha256sum --check --strict
    cp -al "$input/rt" "$folder/rt"
    cp -a "$input/load_options.json" "$folder/load_options.json"
    nice -n 10 "$BL" -b --factory-startup -t 3 --disable-autoexec "$input/model.blend" --python-exit-code 4 --python "$base/optimize.py" -- "$folder"
    nice -n 10 "$BL" -b --factory-startup -t 3 --disable-autoexec "$folder/model.blend" --python-exit-code 4 --python "$base/verify.py" -- "$folder"
    printf '%s  %s\n' "$expected" "$input/model.blend" | sha256sum --check --strict
done
