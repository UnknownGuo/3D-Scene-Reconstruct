"""Compatibility entry for Blender -P check_scene.py -- <site> <batch>."""

import sys
from pathlib import Path

OUTDOOR = Path(__file__).resolve().parent
if str(OUTDOOR) not in sys.path:
    sys.path.insert(0, str(OUTDOOR))

from scene_pipeline.delivery import load_style
from scene_pipeline.delivery.artifacts import digest, read
from scene_pipeline.delivery.reader import reopen, snapshot_objects, verify_scene
from scene_pipeline.delivery.surface import shore_tiles, validate_surface


def openfile(f):
    reopen(load_style(OUTDOOR), f)


def snapshot():
    return snapshot_objects(load_style(OUTDOOR).C.scene.objects)


def verify(s, batch):
    verify_scene(load_style(OUTDOOR), OUTDOOR / "jobs" / s / batch / "assembly", s)


if __name__ == "__main__":
    verify(*sys.argv[sys.argv.index("--") + 1 :])
