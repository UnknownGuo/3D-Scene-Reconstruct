#!/bin/bash
set -euo pipefail
D="$("$V" -c "from foundation import *; print(src(load('case.json')['coarse']))")"
mkdir -p tmp
cp "$D"/{split_decisions.json,shells.npz} .
g++ -O3 -std=c++17 -shared -fPIC "$CORE/clip.cpp" -o tmp/clip.so
"$V" "$CORE/nativeqa.py"
t=$(mktemp -d "$PWD/tmp/audit.XXXXXX")
"$SIONNA_PY" "$CORE/../tools/check_rt.py" --native rt --report "$t/verified_rt.json"
mv "$t/verified_rt.json" verified_rt.json; rmdir "$t"
