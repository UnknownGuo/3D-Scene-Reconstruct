"""Inspect broad elevated roof regions. Re-export the original outdoor API."""

from observation import *
import ridge
from scipy.spatial import ConvexHull, QhullError
from dataclasses import dataclass

from scene_pipeline.roofs import inputs as _inputs, regions as _regions
from scene_pipeline.roofs.evidence import (
    close_holes,
    components,
    dilation,
    localfit,
    measured_floor,
    profile,
    quant,
    rigid,
    walls,
)


def plan(d, p, a, xy, origin):
    return _regions.plan(d, p, a, xy, origin, sheets=ridge.sheets, keep=keep)


def inspect(root):
    grid, plane, land = _inputs.read_layers(root, arrays=arrays)
    points, origin = _inputs.read_points(root)
    return plan(grid, plane, land, points, origin)


if __name__ == "__main__":
    root = path_for(*sys.argv[1:3])
    groups, control = inspect(root)
    for v in control["candidates"]:
        print(
            v["n"],
            round(v["thickness"], 2),
            *(round(v[k], 2) for k in ["sem", "measured", "rigid", "relative"]),
            v["seed"],
        )
    for v in control["regions"]:
        print(json.dumps(v, default=conv))
