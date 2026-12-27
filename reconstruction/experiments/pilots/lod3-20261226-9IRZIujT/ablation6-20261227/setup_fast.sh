#!/bin/bash
set -euo pipefail
umask 077
export UV_HTTP_TIMEOUT=25
uv="$HOME/.local/bin/uv"
"$uv" venv --python /usr/bin/python3 .detector-fast
"$uv" pip install --python .detector-fast/bin/python --no-deps --index https://download.pytorch.org/whl/cpu 'torch==2.7.1' 'torchvision==0.22.1'
"$uv" pip install --python .detector-fast/bin/python --index https://pypi.org/simple 'transformers==4.57.3' 'sympy==1.14.0' pillow numpy setuptools networkx jinja2 filelock fsspec
.detector-fast/bin/python -c 'import torch,transformers; print(torch.__version__,transformers.__version__)'
