#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
g++ -shared -fPIC -std=c++17 -O2 -DNDEBUG cdt.cpp -o "tmp/cdt.$$.so" -lgmp -lmpfr
mv "tmp/cdt.$$.so" cdt.so
g++ -shared -fPIC -std=c++17 -O3 -ffp-contract=off measure.cpp -o "tmp/measure.$$.so"
mv "tmp/measure.$$.so" measure.so
g++ -shared -fPIC -std=c++17 -O3 -ffp-contract=off tiles.cpp -o tmp/tiles.$$.so && mv tmp/tiles.$$.so tiles.so
g++ -shared -fPIC -std=c++17 -O2 -DNDEBUG topology.cpp -o tmp/topology.$$.so -lgmp -lmpfr && mv tmp/topology.$$.so topology.so
