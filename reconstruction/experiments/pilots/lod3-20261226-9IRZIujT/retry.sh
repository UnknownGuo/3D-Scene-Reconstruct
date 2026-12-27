#!/usr/bin/env bash
source env.sh
for src in "$@";do
 name=${src#*/};name=${name#transfer/};name=${name#e2e/}
 q="$A/jobs/v2/$name";mkdir -p "$(dirname "$q")"; mkdir "$q"
 for z in vision source.json side_sources.json roof.png facades.json walls.png bands.json surface.npz cloud.npz relief.png side{0,1,2,3}.{png,npz};do
 if [[ -e "$src/$z" ]];then cp -r "$src/$z" "$q/";fi;done
 ./agent "$name" v2 --resume > "logs/v2-${name##*/}" 2>&1 && echo "done $name" || { echo "failure $name";tail -10 "logs/v2-${name##*/}"; }
done
