#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
g++ -std=c++17 -fPIC -shared -O2 -DNDEBUG inside.cpp -o inside.so -lmpfr -lgmp
echo COMPILED
