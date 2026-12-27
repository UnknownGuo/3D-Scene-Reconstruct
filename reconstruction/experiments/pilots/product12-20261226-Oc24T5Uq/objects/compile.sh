#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
sha256sum "$M44/clip3.cpp"
g++ -std=c++17 -O2 -DNDEBUG -fPIC -shared "$M44/clip3.cpp" -o clip.so
g++ -std=c++17 -O2 -DNDEBUG -fPIC -shared physical.cpp -o physical.so -lmpfr -lgmp
echo COMPILED
