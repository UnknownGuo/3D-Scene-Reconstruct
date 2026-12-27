#!/bin/bash
# New immutable snapshots only. An interrupted copy remains in .pending.*
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
kind="$1"; shift
case "$kind" in
01_roofs) product=phase1;;
02_topology) product=phase2;;
03_unseen) product=phase3;;
*) exit 2;;
esac
source env.sh ""
root="$W/checkpoints";mkdir -p "$root"
[[ ! -e "$root/$kind" && -s "$W/products/$product/verified.json" ]]
tmp=$(mktemp -d "$root/.pending.$kind.XXXXXXXX")
mkdir -p "$tmp/products" "$tmp/replay/checks"
cp -a --reflink=auto src bin tests env.sh meta logs docs "$tmp/"
cp -a --reflink=auto "products/$product" "$tmp/products/"
cp -a --reflink=auto replay/checks/cross_run.json "$tmp/replay/checks/"
for item in "$@";do
  [[ $item != /* && $item != *..* && -e $item ]]
  mkdir -p "$tmp/$(dirname "$item")"
  cp -a --reflink=auto "$item" "$tmp/$(dirname "$item")/"
done
(
cd "$tmp"
[[ -z "$(find . -type l -print -quit)" ]]
date -u +%FT%TZ > SAVED_UTC
printf '%s\n' "$kind" > SNAPSHOT
[[ -s "./products/$product/verified.json" ]]
find . -type f ! -name RECOVERY.sha256 -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum > RECOVERY.sha256
sha256sum --check --quiet RECOVERY.sha256
)
chmod -R a-w "$tmp"
mv -T --no-clobber "$tmp" "$root/$kind"
test ! -e "$tmp"
cd "$root/$kind"
wc -l RECOVERY.sha256; du -sh .
sha256sum RECOVERY.sha256 |tee "$root/$kind.sha256"
printf 'CHECKPOINT_OK %s %s\n' "$kind" "$(cat SAVED_UTC)"
