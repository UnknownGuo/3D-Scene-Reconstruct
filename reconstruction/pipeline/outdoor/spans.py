"""Assess roof sections, keeping public helpers used by structure and tile consumers."""

from plateaus import *
from builders import objects, mesh_v5p
import shapely as sh
from shapely.geometry import Polygon
from scipy.spatial import cKDTree

from scene_pipeline.roofs import footprints as _footprints, inputs as _inputs, sections as _sections
from scene_pipeline.roofs.footprints import cells, centres, dominant


def largest(poly):
    return max(objects.multis(poly), key=lambda v: v.area, default=None)


def choose_shape(match, mask, danger, proposed, domain):
    return _footprints.choose_shape(
        match, mask, danger, proposed, domain, keep=keep, ringmask=objects.ringmask, largest=largest
    )


def volume(poly, zbase, p):
    mesh = ridge.prism(poly, zbase, p) if p else mesh_v5p.level_mesh(poly, 1.0)
    return (
        mesh.is_watertight
        and mesh.is_winding_consistent
        and mesh.volume > 0
        and mesh.area_faces.min() > 1.0e-6
    )


def generate(region, normal, uid, z, m, wet, prior, obs):
    return _sections.generate(
        region,
        normal,
        uid,
        z,
        m,
        wet,
        prior,
        obs,
        ridge=ridge,
        choose_shape=choose_shape,
        volume=volume,
        raster=objects.raster,
    )


def assess(root):
    grid, plane, land = _inputs.read_layers(root, arrays=arrays)
    old = load(root / "assembly/buildings.json")
    points, origin = _inputs.read_points(root)
    records, data = plan(grid, plane, land, points, origin)
    return _sections.assess_groups(records, data, grid, plane, land, old, generate=generate)


if __name__ == "__main__":
    root = path_for(*sys.argv[1:3])
    choice, data = assess(root)
    for q in data["partition"]:
        for t in q.get("parts", []):
            t.pop("footprint")
            print(t)
        print({k: v for k, v in q.items() if k != "parts"})
    print(len(choice))
