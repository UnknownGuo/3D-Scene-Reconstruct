#!/bin/bash
# Stage only source/configuration into a new empty development directory. Never resume into an old output.
set -euo pipefail
umask 077
src="$(cd "$(dirname "$0")" && pwd -P)"
if [[ $# -gt 0 ]];then
    dest="$(realpath -m "$1")"
    if [[ ! -d "$dest" ]]; then mkdir -p "$dest";fi
else
    dest="$(mktemp -d "$(dirname "$src")/lod22-replay-XXXXXXXX")"
fi
[[ -z "$(find "$dest" -mindepth 1 -maxdepth 1 -print -quit)" ]] || { echo "Empty destination required" >&2;exit 67; }
echo "RUN_DIRECTORY=$dest"
cp -r "$src"/{src,config} "$dest/"
if [[ -d "$src/publish" && -f "$src/document.sh" ]];then cp -r "$src/publish" "$dest/";fi
if [[ -f "$src/README.md" ]];then cp "$src/README.md" "$dest/";fi
cp "$src"/{one.sh,runtime.sh,env.sh,case.sh,package.sh,native.sh,replay.sh} "$dest/"
for entry in batch.sh all.sh document.sh export_scene.sh run_group.sh; do if [[ -f "$src/$entry" ]];then cp "$src/$entry" "$dest/";fi;done
source "$dest/runtime.sh"
mkdir logs
g++ -O3 -std=c++17 -fPIC -shared src/depth.cpp -o depth.so
for name in hall tower village home;do
    echo "START $name $(date -u +%FT%TZ)"
    if ! bash one.sh "$name" >"logs/$name.log" 2>&1;then tail -20 "logs/$name.log";exit 1;fi
    echo "DONE $name $(date -u +%FT%TZ)"
done
"$V" "$X/src/qualify.py"
if [[ "${ALL_SCENES:-1}" == 1 ]];then
    bash all.sh
    if [[ -f document.sh && "${RENDER:-1}" == 1 && "${DOCUMENT:-1}" == 1 ]];then bash document.sh;fi
fi
