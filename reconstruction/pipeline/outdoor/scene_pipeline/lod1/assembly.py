"""Build independent baseline and active assemblies from one map snapshot."""

from collections import Counter
import shutil

import numpy as np

from coreio import load, log, require, save, sha
from scene_pipeline.contracts import MAP_INPUTS
from .ground import lower_under_roofs
from .. import water_state, water_survey
from .placement import assign_materials, envelopes, reseat_vehicles


OBJECT_TABLES = ("buildings", "trees", "vehicles")


def map_inputs(scene):
    return {name:sha(scene.out/name) for name in MAP_INPUTS}


def _snapshot(scene, expected):
    """Check the copies that will actually enter both terrain operators."""
    base, out = scene.root / "base", scene.root / "assembly"
    # Check both targets before touching either copy. A shared structure
    # pass may legitimately expose a read-only link to another assembly.
    water_survey.check_evidence(scene.root)
    for folder in (base, out):
        require(not folder.is_symlink() and not any((folder/n).is_symlink() for n in MAP_INPUTS),
                'linked map destination')
    for folder in (base, out):
        folder.mkdir(exist_ok=True)
        for name in MAP_INPUTS:
            shutil.copyfile(scene.out / name, folder / name)
    for name in MAP_INPUTS:
        require(sha(base/name) == sha(out/name) == expected[name],
                'map snapshot changed during assembly: ' + name)
    water_survey.check_evidence(scene.root)
    return base, out


def _statuses(folder):
    return {
        name: Counter(row["status"] for row in load(folder / (name + ".json")))
        for name in OBJECT_TABLES
    }


def _baseline(scene, base, operators, floor_test):
    operators.terrain.run(scene.key)
    floor_test(scene, base)
    operators.ob.run(scene.key)
    operators.cars.run(scene.key)
    counts = _statuses(base)
    save(
        base / "baseline.json",
        dict(
            counts=counts,
            terrain=load(base / "land.json"),
            weights=sha(scene.root / "semantic.json"),
        ),
    )
    log("V5 operators", counts)
    return counts


def _revise_grade(out, store):
    grid = store.arrays(out / "grid.npz")
    plane, changes = lower_under_roofs(grid, store.arrays(out / "plane.npz"))
    store.persist(out / "plane.npz", **plane)
    domain = load(out / "domain.json")
    require(not {'terrain_votes', 'terrain_land'} & domain.keys(), 'map cannot declare assembly votes')
    domain.update(plane=sha(out / "plane.npz"), roof_guard=changes)
    save(out / "domain.json", domain)
    return grid, plane, changes


def assemble(scene, *, inputs, scope, store, floor_test, fill, seat, materials):
    """Scope is selected per directory so terrain variants can leave base untouched."""
    base, out = _snapshot(scene, inputs)
    original = _baseline(scene, base, scope(scene, base), floor_test)
    grid, plane, changes = _revise_grade(out, store)

    operators = scope(scene, out)
    operators.terrain.run(scene.key)
    land = floor_test(scene, out)
    added = fill(land, plane)
    store.persist(out / "land.npz", **land)
    floor_test(scene, out)

    built = envelopes(scene.key, out, grid, operators, seat)
    assign_materials(scene, out, land, grid, materials)
    floor_test(scene, out)
    written, height = water_state.read_layer(out / "land.npz")
    require(set(written) == set(land) and all(
        written[k].dtype == a.dtype and np.array_equal(written[k], a, equal_nan=True)
        for k, a in land.items()), "assembly changed measured terrain")
    del written
    reseat_vehicles(scene.key, out, land, built, operators.transport)

    water_survey.check_evidence(scene.root)
    active = _statuses(out)
    # Bind the actual post-material surface only after both workspaces
    # completed. An input declaration alone could be copied from a clean
    # sibling onto a different, previously assembled surface.
    require(height == sha(out / "land.npz"), "assembly ground changed during placement")
    domain = load(out / "domain.json")
    domain.update(terrain_votes=water_survey.GRID_VOTES, terrain_land=water_state.terrain_result(out, height))
    save(out / "domain.json", domain)
    save(
        out / "pre_mesh.json",
        dict(
            baseline=original, active=active, adjusted_ground_regions=changes, added_display=added
        ),
    )
    log("before solids", active)
    return out
