#!/usr/bin/env bash
# Resume only after verified fusion and semantic receipts. No refinement stages.
set -euo pipefail
cd "$X"
site=$1
version=$2
cache=$3
fusionjob=$4
maskjob=$5
for part in "$site" "$version" "$cache" "$fusionjob" "$maskjob";do
  [[ $part =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}$ ]] || exit 20
done
root=jobs/$site/$version
while true;do
  for job in "$fusionjob" "$maskjob";do
    if test -s "logs/$job.exit" && test "$(cat "logs/$job.exit")" != 0;then
      echo "Prior stage failed: $job"
      exit 10
    fi
  done
  if test -s "logs/$fusionjob.exit" && test -s "logs/$maskjob.exit";then break;fi
  sleep 15
done
test -s "$root/fusion.json" && test -s "$root/mvs/fused.ply" && test -s "$root/mvs/fused.ply.vis" || exit 11
test -s "$root/masks/binding.json" && test -s "checks/$site/$cache/published.json" || exit 12
test ! -e "$root/assembly/Scene.blend" || exit 13
"$GP" -u semantic.py "$site" "$version"
"$V" -u prefetch_masks.py verify "$site" "$version" "$cache"
bash back.sh "$site" "$version" observation
test -s "$root/assembly/Scene.blend" && test -s "$root/assembly/qa.json" && test -s "$root/assembly/Scene.ui.json" || exit 14
echo "coarse scene exported and reopened"
