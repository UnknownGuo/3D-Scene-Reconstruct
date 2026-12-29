"""LoD1 command and compatibility exports for V5, continuity and structure passes."""

# Preserve the import order and observation exports used by "from builders import *".
import observation as _store
from observation import *
import contextlib
import shutil
import types
from collections import Counter

import terrain
import objects
import cars
import seat
import align
import ridge
import facade
import transport
import mesh_v5p
import shapely as sh
import trimesh
from votes import materials

from scene_pipeline.lod1 import assembly as _assembly, ground as _ground, solids as _solids
from scene_pipeline.lod1.ground import lower_under_roofs
from scene_pipeline.lod1.v5 import bind as _bind, clone


def scope(q, out):
    return _bind(
        q,
        out,
        arrays=arrays,
        objects=objects,
        modules=(terrain, cars, seat, align, ridge, facade, transport),
    )


def floor_test(q, out):
    return _ground.validate_land(arrays(out / "land.npz"))


def render_only_fill(a, p):
    return _ground.fill_display(a, p, extend=extend)


def build(q, *, scope_fn=None):
    inputs = _assembly.map_inputs(q)
    if isinstance(q, _store.Scene):
        from scene_pipeline.water_survey import check_map
        from water_guard import verify_assembly_water
        check_map(q)
        if verify_assembly_water(q.out) or q.out.is_symlink():
            # A direct rebuild must use the same supports as the screened
            # or inherited batch, even when the parent was unscreened.
            from continuity import updated
            require(scope_fn is None or scope_fn is updated, 'screened terrain scope')
            scope_fn = updated
    return _assembly.assemble(
        q,
        inputs=inputs,
        scope=scope if scope_fn is None else scope_fn,
        store=_store,
        floor_test=floor_test,
        fill=render_only_fill,
        seat=seat,
        materials=materials,
    )


def geometry(q, out):
    floor_test(q, out)
    return _solids.build_solids(
        q,
        out,
        library=P / "assets/vehicles",
        persist=persist,
        sh=sh,
        ridge=ridge,
        mesh=mesh_v5p,
        trimesh=trimesh,
    )


if __name__ == "__main__":
    root = path_for(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "first")
    with exclusive(root, "objects"):
        q = Scene(root, check=False)
        out = build(q)
        geometry(q, out)
