#!/bin/bash
set -euo pipefail
umask 077
uv="$HOME/.local/bin/uv"
"$uv" venv --python /usr/bin/python3 .detector-cpu
UV_HTTP_TIMEOUT=25 "$uv" pip install --python .detector-cpu/bin/python --index https://download.pytorch.org/whl/cpu 'torch==2.7.1' 'torchvision==0.22.1'
UV_HTTP_TIMEOUT=25 "$uv" pip install --python .detector-cpu/bin/python 'transformers==4.57.3' pillow
.detector-cpu/bin/python -c 'import torch,transformers; print(torch.__version__,transformers.__version__)'
