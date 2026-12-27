#!/bin/bash
set -euo pipefail
umask 077
uv="$HOME/.local/bin/uv"
"$uv" venv --python /usr/bin/python3 .detector
"$uv" pip install --python .detector/bin/python --index https://download.pytorch.org/whl/cu128 torch torchvision
"$uv" pip install --python .detector/bin/python 'transformers==4.57.3' pillow
.detector/bin/python -c 'import torch,transformers; print(torch.__version__,transformers.__version__,torch.cuda.is_available())'
