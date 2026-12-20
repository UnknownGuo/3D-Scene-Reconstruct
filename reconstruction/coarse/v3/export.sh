set -eu
python -u src/overview3.py
env -u PYTHONPATH "${RECON_BLENDER:-blender}" -b --factory-startup --disable-autoexec -t 3 --python-exit-code 1 --python "$X/src/pack3.py"
env -u PYTHONPATH "${RECON_BLENDER:-blender}" -b --factory-startup --disable-autoexec -t 3 "$SCENE_OUT/A/scene.blend" --python-exit-code 1 --python "$X/src/reopen3.py"
