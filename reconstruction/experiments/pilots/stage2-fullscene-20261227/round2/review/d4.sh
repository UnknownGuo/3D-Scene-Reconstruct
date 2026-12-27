set -euo pipefail
s=$1; t=$2; extras=();if [[ -s private/curb2/$s/patch.json ]];then extras+=(private/curb2/$s/patch.json);fi
"$V" src/lock.py freeze locks/d4/$s $s $t/$s arch/out/$s/patch.json axis/out/$s/patch.json seat_v3/$s/patch.json "${extras[@]}"
sha256sum review/{integrate4.sh,display4.py,test_underlay.py} > locks/d4/$s/overlay.sha
for v in assembled_d4 replay_d4; do
 sha256sum -c locks/d4/$s/overlay.sha
 bash review/integrate4.sh locks/d4 $s $v
 if (( ${#extras[@]} ));then SCENE=$v/$s; "$BL" -b --factory-startup -t 2 --disable-autoexec "$SCENE/model.blend" --python-exit-code 9 -P review/test_underlay.py;fi
done
"$V" src/lock.py compare assembled_d4/$s replay_d4/$s
DUP=replay_d4/$s "$V" checks/test_repeat.py
