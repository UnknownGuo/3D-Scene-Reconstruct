"""Drive the optional structure pass between immutable coarse and revised outputs."""

import numpy as np

from coreio import X, load, log, require, save, sha
from lock_scene import mutable
from scene_pipeline.revisions import package_hashes
from .handoff import input_links, share_outputs, start_assembly
from .inventory import combine, footprint, objects_away_from_roofs
from .surface import revise_surface


def _reproject(scene, work, revised, grid):
    from builders import floor_test, materials

    log("material re-projection")
    before = revised["h"].copy()
    folder = scene.out
    scene.out = work
    try:
        materials(scene, revised, grid)
    finally:
        scene.out = folder
    require(np.array_equal(before, revised["h"], equal_nan=True), "material layer changed surface")
    floor_test(scene, work)


def _rebuild(scene, parent, work, groups):
    from builders import floor_test, objects
    from observation import arrays, persist

    start_assembly(parent, work)
    grid, plane, land = [arrays(parent / (name + ".npz")) for name in ("grid", "plane", "land")]
    revised, evidence, controls = revise_surface(land, plane, groups)
    buildings, report = combine(load(parent / "buildings.json"), groups, plane)
    report.update(controls)
    built = objects.raster(footprint(buildings), scene.shape)
    require(not (built & (land["w"] > 0)).any(), "proposed building crosses water")
    save(work / "buildings.json", buildings)
    np.save(work / "built.npy", built)
    persist(work / "section_evidence.npz", **evidence)
    persist(work / "land.npz", **revised)
    floor_test(scene, work)
    log(
        "sections",
        len(report["sections"]),
        "reclassified",
        controls["withdrawn"],
        "preserved",
        controls["preserved"],
    )

    for kind in ("trees", "vehicles"):
        records = load(parent / (kind + ".json"))
        report[kind + "_moved_to_candidates"] = objects_away_from_roofs(
            records, buildings, revised, evidence["changes"], report
        )
        save(work / (kind + ".json"), records)
    _reproject(scene, work, revised, grid)
    return report


def _finish(scene, parent, work, data):
    from builders import geometry

    report = data["assembly"]
    save(
        work / "vehicle_audit.json",
        dict(
            parent=load(work / "vehicle_audit.json"),
            structure_conflicts=report["vehicles_moved_to_candidates"],
            checks="Final support re-tested on re-opened scene.",
        ),
    )
    data["demotion_map"] = sha(work / "section_evidence.npz")
    save(
        work / "facades.json",
        dict(
            exterior_sections=data["regions"],
            legacy=load(parent / "facades.json"),
            retired=report["replaced"],
        ),
    )
    inventory = geometry(scene, work)
    require(
        all(
            item["status"] != "candidate" for item in inventory if item["id"] in report["sections"]
        ),
        "insufficient final views",
    )
    data["output_inventory"] = sha(work / "inventory.json")
    data["ground"] = sha(work / "land.npz")


def run(root, dest):
    """Publish structure.json last, after either a verified handoff or a rebuild."""
    from observation import Scene
    from spans import assess

    mutable(dest)
    require(
        not (dest / "assembly").exists() and not (dest / "structure.json").exists(),
        "fresh location required",
    )
    input_links(root, dest)
    scene = Scene(dest, check=False)
    parent, work = root / "assembly", dest / "assembly"
    groups, data = assess(root)
    code = {
        name: sha(X / name) for name in ("plateaus.py", "spans.py", "structure_pass.py", "BROAD.md")
    }
    code.update(package_hashes(X, sha))
    data.update(
        parent=root.name,
        code=code,
        old_scene=sha(parent / "Scene.blend"),
        source=scene.source["digest"],
        applied=bool(groups),
    )
    if not groups:
        share_outputs(root, dest)
        save(dest / "structure.json", data)
        log("no structural changes")
        return

    data["assembly"] = _rebuild(scene, parent, work, groups)
    _finish(scene, parent, work, data)
    save(dest / "structure.json", data)
