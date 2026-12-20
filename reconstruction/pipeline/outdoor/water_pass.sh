#!/usr/bin/env bash
# Optional last pass on already reviewed coarse scenes. It never opens held-out images.
set -euo pipefail
cd "$X"
site=$1
batch=$2
tag=$3
result=$4
for k in "$site" "$batch" "$tag" "$result"; do [[ $k =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}$ ]] || exit 30;done
src="jobs/$site/$batch"; dst="jobs/$site/$result"
test -s "$src/assembly/qa.json" && test -s "$src/diagnostics/health.json" && ! test -e "$dst" || exit 31
"$V" -u water_review.py "$site" "$batch" "$tag" "$result"
if ! test -d "$dst";then echo "Conserved $src, no action";exit 0;fi
test -s "$dst/surface.json"
bash export.sh "$site" "$result"
"$V" -u view.py "$site" "$result"
"$V" -u diagnose.py "$site" "$result"
if test -s "jobs/$site/first/diagnostics/gaps.json";then "$V" -u diagnose_gaps.py "$site" first "$result";fi
"$V" -u check_water_review.py "$site" "$batch" "$result"
echo 'Coarse surface export checked'
