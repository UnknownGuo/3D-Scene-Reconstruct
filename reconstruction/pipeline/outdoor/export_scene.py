"""Compatibility entry for Blender -P export_scene.py -- <site> <batch>."""

import sys
from pathlib import Path

OUTDOOR = Path(__file__).resolve().parent
if str(OUTDOOR) not in sys.path:
    sys.path.insert(0, str(OUTDOOR))

from scene_pipeline.delivery import load_style
from scene_pipeline.delivery.artifacts import digest, read
from scene_pipeline.delivery.surface import shore_tiles, validate_surface
from scene_pipeline.delivery.writer import write_scene


def pack(s, batch):
    write_scene(load_style(OUTDOOR), OUTDOOR / "jobs" / s / batch / "assembly", s, batch)


if __name__ == "__main__":
    pack(*sys.argv[sys.argv.index("--") + 1 :])
