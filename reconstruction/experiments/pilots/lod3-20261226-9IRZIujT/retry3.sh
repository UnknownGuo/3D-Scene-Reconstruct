#!/usr/bin/env bash
source env.sh
for src in "$@";do
 name=${src#*/};name=${name#transfer/};name=${name#e2e/};name=${name#v2/}
 q="$A/jobs/v3/$name";mkdir -p "$(dirname "$q")"; mkdir "$q"
 for z in vision source.json side_sources.json roof.png facades.json walls.png bands.json surface.npz cloud.npz relief.png side{0,1,2,3}.{png,npz};do
 if [[ -e "$src/$z" ]];then cp -r "$src/$z" "$q/";fi;done
 ./agent "$name" v3 --resume > "logs/v3-${name##*/}" 2>&1 && echo "done $name" || { echo "failure $name";tail -10 "logs/v2-${name##*/}"; }
done
