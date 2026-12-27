set -euo pipefail
s=industrial
"$V" src/lock.py freeze locks/c3/$s $s ground_b/candidate/$s arch/out/$s/patch.json axis/out/$s/patch.json seat_v3/$s/patch.json private/curb2/$s/patch.json
for v in assembled_c3 replay_c3;do bash src/integrate.sh locks/c3 $s $v;done
"$V" src/lock.py compare assembled_c3/$s replay_c3/$s
DUP=replay_c3/$s "$V" checks/test_repeat.py
