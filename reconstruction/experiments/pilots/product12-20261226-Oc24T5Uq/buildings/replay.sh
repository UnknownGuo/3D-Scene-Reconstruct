#!/usr/bin/env bash
# Build in a private child directory. Existing baseline, decisions, and observations remain unchanged.
set -euo pipefail
umask 077
source "$(dirname "$(realpath "$0")")/setup.sh"
action="$1"
case "$action" in
  verify) exec nice -n 8 taskset -c "$PIDS" bash live.sh test_release.py ;;
  prepare|audit|frozen|full) ;;
  *) echo 'usage: bash replay.sh verify|prepare|audit|frozen|full' >&2; exit 2 ;;
esac
parent="$M"
child="$(mktemp -d "$M/replay.XXXXXXXX")"
echo "Replay output $child/work"
export P12_ORIGINAL="$parent"
export P12_PRIMARY="$P"
mkdir -m 700 "$child/work"
printf '%s\n' 'source "$P12_PRIMARY/env.sh"' > "$child/env.sh"
cp "$parent"/*.sh "$parent"/*.py "$parent"/spatial.cpp "$child/work/"
cd "$child/work"
source setup.sh
test "$M" = "$child/work"
test "$P" = "$P12_PRIMARY"
unset P12_BASE P12_LOWER P12_TERRAIN P12_RULES P12_ALT
if [[ "$action" == full ]]; then
    g++ -std=c++17 -O2 -DNDEBUG -fPIC -shared spatial.cpp -lgmp -lmpfr -o spatial.so
else
    cp "$parent/spatial.so" .
fi
# Preserve the same modeling bounding boxes and the archived screen that identifies
# the unresolved, well-observed cohort for additional generic profile attempts.
for site in $SITES; do
    mkdir -p "base/$site" "lod22/$site"
    cp "$parent/base/$site/ready.json" "base/$site/"
    cp "$parent/lod22/$site/decisions.json" "lod22/$site/"
done
if [[ "$action" == full ]]; then
    "$V" -u observe.py obs
    "$V" -u sight.py sight
    for site in $SITES; do
        cmp "$parent/sight/$site/ready.json" "sight/$site/ready.json"
    done
else
    ln -s "$parent/obs" obs
    ln -s "$parent/sight" sight
fi
if [[ "$action" == prepare ]]; then
    bash live.sh test_release.py --fixture
    exit 0
elif [[ "$action" == audit ]]; then
    mkdir product4
    cp -R "$parent/product4/base" "$parent/product4/lod22" product4/
    ln -s "$parent/seated4" seated4
else
    "$V" -u base.py pass2
    bash p4.sh
    bash phase4.sh $SITES
    bash send4.sh rerun4 a_full b_block reservoir vineyard
    more_sites=(industrial village_farm plymouth)
    bash more4.sh extra4 "${more_sites[@]}"
    P12_ALT=local bash more4.sh local4 "${more_sites[@]}"
    P12_ALT='seat complete carve' bash more4.sh adj4 "${more_sites[@]}"
    P12_ALT='edge edge_full edge_local' bash more4.sh rim4 "${more_sites[@]}"
    P12_ALT='preserve_edge preserve_complete preserve_seat' bash more4.sh keep4 "${more_sites[@]}"
    bash finish4.sh "${more_sites[@]}"
fi
bash carry.sh $SITES
bash live.sh passage.py
bash live.sh precision_replay.py final4h/lod22 release_evidence $SITES
bash live.sh absolute.py historical4h final4h/lod22 $SITES
bash live.sh absolute.py historical4h final4h/lod22
bash live.sh ray_candidates.py candidates4h
bash live.sh cap_proof.py candidates4h patch4h
bash live.sh bundle.py delivery release_evidence historical4h candidates4h
bash live.sh test_release.py --compare "$parent"
echo "Verified output $child/work/delivery/report.json"
