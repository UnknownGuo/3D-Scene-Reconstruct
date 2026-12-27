export BLENDER=${BLENDER:-$HOME/data3/tools/blender-5.2.2-linux-x64/blender}
export SIONNA_PY=${SIONNA_PY:-$HOME/data/rt_venvs/sionna_rt22/bin/python}
export CORE=$(realpath "$CO/../candidate/reconstruction/coarse_auto/auto")
export CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$X/src:$X/deps:$CORE
export LC_ALL=C.UTF-8
export MPLCONFIGDIR=$X/.mpl MPLBACKEND=Agg
export MATSITE=$HOME/data/rt_venvs/sionna_rt22/lib/python3.12/site-packages
