#!/bin/bash
set -euo pipefail
G=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source "$G/../../../product12-20261226-Oc24T5Uq/env.sh"
export TMPDIR="$G/tmp" MPLCONFIGDIR="$G/mpl" XDG_CACHE_HOME="$G/cache" DRJIT_NUM_THREADS=3
cd "$G"
root=$(realpath -m -- "${1:-$G/out}"); shift || :
[[ $root == "$G/"* ]] || exit 9
if (( $# == 0 ));then set -- $SITES;fi
for s in "$@";do [[ $s =~ ^[A-Za-z0-9_]+$ && " $SITES " == *" $s "* ]] || exit 10;done
if [[ -e $root ]];then
  "$V" -B -c 'from pathlib import Path;import sys;d=Path(sys.argv[1]);sys.exit(11 if not d.is_dir() or any(d.iterdir()) else 0)' "$root"
else mkdir "$root";fi
ulimit -v 12582912
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$G/runtime"
for f in cdt measure tiles topology;do
  if [[ ! -s $f.so || $f.cpp -nt $f.so ]];then bash compile.sh;break;fi
done
for site in "$@"; do nice -n 8 taskset -c 8-11 "$V" -B -u produce.py "$site" "$root";done
