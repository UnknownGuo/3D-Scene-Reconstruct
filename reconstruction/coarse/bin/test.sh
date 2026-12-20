#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source session.sh
mkdir -p work logs
build=$(mktemp -d "$C/work/test.XXXXXX")
trap 'rm -f "$build/tri.so"; rmdir "$build"' EXIT
g++ -O3 -std=c++17 -shared -fPIC src/tri.cpp -o "$build/tri.so"
export COARSE_RASTER="$build/tri.so"
python -m unittest discover -s tests -v
