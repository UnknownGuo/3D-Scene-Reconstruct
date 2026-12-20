#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")/.."
export BA_ROOT="$PWD"
export PY="${RECON_PYTHON:-$(command -v python3)}"
export BL="${RECON_BLENDER:-$(command -v blender || printf blender)}"
j=test_$(date +%Y%m%d%H%M%S)
mkdir -p runs/"$j"/steps
trap 'mv "runs/$j" "tests/$j"' EXIT
echo '{"target":"vineyard/judge02:B002","session":"offline","outputLimit":100}' >runs/"$j"/job.json
echo '{"model":"opencode-go/deepseek-v4.1-flash","thinking":"max"}' >runs/"$j"/request.json
node tests/local_worker.mjs "$j"
