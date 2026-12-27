source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" ""
export U=$W/upgrade
export PYTHONPATH="$U/src:$PYTHONPATH:$W/src/third:$UPSTREAM/outdoor"
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
cd "$W"
