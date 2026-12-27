#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
export PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
if test ! -d third/manifold3d-*.dist-info;then
 python3 -B -m pip install --target "$E/third" --no-deps --no-compile --only-binary=:all: --timeout 12 --retries 1 manifold3d==3.3.2
fi
"$V" -B -c 'import sys;sys.path.insert(0,"third");import manifold3d as M;print(M.Manifold.cube().volume())'
