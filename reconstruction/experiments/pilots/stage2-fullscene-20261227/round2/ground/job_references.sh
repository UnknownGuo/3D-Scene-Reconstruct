#!/bin/bash
set -uo pipefail; umask 077; log="$HOME/logs/s2g2_references"; test ! -e "$log.log" && test ! -f "$log.exit" || exit 3; (set -euo pipefail; B=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P); G="$B/round2/ground"; source "$B/../product12-20261226-Oc24T5Uq/env.sh"; export MPLCONFIGDIR="$G/mpl" TMPDIR="$G/tmp" XDG_CACHE_HOME="$G/cache"; cd "$B"; cd "$G"; ulimit -v 12582912; mkdir reference_rays; for site in $SITES; do taskset -c 8-10 "$V" -B -u -c 'from rays_gate import *
site=sys.argv[1]
for name,folder in [('"'"'frozen'"'"',P/'"'"'revision2/terrain/out'"'"'),('"'"'round1'"'"',PRIOR.parent/'"'"'paired_v2'"'"')]:
 a,r=cast(site,folder,HERE/'"'"'reference_rays'"'"'/name);check=load(PRIOR/site/'"'"'audit.json'"'"');require(r['"'"'mesh'"'"']==check['"'"'source_sha256'"'"' if name=='"'"'frozen'"'"' else '"'"'candidate_sha256'"'"'],'"'"'source mismatch'"'"')
 if name=='"'"'frozen'"'"':
  matching=[path for path in [P/'"'"'qa/clear4h'"'"'/site,P/'"'"'revision2/qa/clear'"'"'/site] if (path/'"'"'results.json'"'"').is_file() and load(path/'"'"'results.json'"'"')['"'"'mesh'"'"']==r['"'"'mesh'"'"']]; require(len(matching)==1 and contact(matching[0])[0]==a,'"'"'unmatched frozen contact IDs'"'"')
 print(name,site,a,flush=True)' "$site"; done) 2>&1 | tee -a "$log.log"; rc=${PIPESTATUS[0]}; printf "%s\n" "$rc" >"$log.exit"; exit "$rc"
