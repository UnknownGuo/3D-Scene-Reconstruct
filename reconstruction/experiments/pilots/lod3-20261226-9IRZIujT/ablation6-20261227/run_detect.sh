#!/bin/bash
set -euo pipefail
umask 077
source runtime.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset CUDA_VISIBLE_DEVICES
uv="$HOME/.local/bin/uv"
find wheels -maxdepth 1 -name '*.whl' ! -name 'setuptools-*' -print0 | xargs -0 "$uv" pip install --python .detector-gpu-new/bin/python --no-index --no-deps
.detector-gpu-new/bin/python -c 'import torch, transformers; print(torch.__version__,transformers.__version__,torch.cuda.is_available()); assert torch.cuda.is_available()'
.detector-gpu-new/bin/python -u src/detect.py
"$PY" -u src/pipeline.py G2
"$PY" -u src/agent.py packet
