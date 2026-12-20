set -euo pipefail
python -u "$C/src/structure.py"
python -u "$V/src/audit.py"
python -u "$V/src/overview.py"
env -u PYTHONPATH "${RECON_BLENDER:-blender}" -b --factory-startup --disable-autoexec -t 3 --python-exit-code 1 --python "$V/src/pack.py"
env -u PYTHONPATH "${RECON_BLENDER:-blender}" -b --factory-startup --disable-autoexec -t 3 "$SCENE_OUT/A/scene.blend" --python-exit-code 1 --python "$V/src/reopen.py"
