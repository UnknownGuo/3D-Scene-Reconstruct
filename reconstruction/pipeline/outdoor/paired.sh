#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
s=$1;kind=$2
name=pair_"$s"_"$kind"
"$V" -u paired.py prepare "$s" "$kind"
bash queue.sh "$name" first dense
bash back.sh "$name" first observation
"$V" -u view.py "$name" first
"$V" -u diagnose.py "$name" first
bash guarded.sh "$name" first lo02
"$V" -u paired.py eval "$s" "$kind"
