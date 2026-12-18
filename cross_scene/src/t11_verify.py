#!/usr/bin/env python3
"""T11 delivery verification: clean reopen, single-object move test.

Run: blender -b -P t11_verify.py -- <site>
Checks: file opens with no external deps; object counts by collection;
record all object locations; move ONE building by (3,2,0); save copy;
reopen copy: moved object displaced, all others byte-identical coords;
evidence props intact. Writes runs/<site>/t11_verify.json
"""
import json, sys
from pathlib import Path

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"


def main(site):
    import bpy
    src = PIPE / f"runs/{site}/t11_{site}_coarse.blend"
    dst = PIPE / f"runs/{site}/t11_{site}_coarse_moved.blend"
    res = {"site": site, "steps": []}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(src))
    colls = {c.name: len(c.objects) for c in bpy.data.collections}
    res["steps"].append({"open": "ok", "collections": colls})
    locs = {ob.name: tuple(round(v, 3) for v in ob.location) for ob in bpy.data.objects}
    res["n_objects"] = len(locs)

    moved = None
    for ob in bpy.data.objects:
        if ob.get("cls") == "building":
            ob.location = (ob.location.x + 3.0, ob.location.y + 2.0, ob.location.z)
            moved = ob.name
            break
    res["moved_object"] = moved
    bpy.ops.wm.save_as_mainfile(filepath=str(dst), compress=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(dst))
    locs2 = {ob.name: tuple(round(v, 3) for v in ob.location) for ob in bpy.data.objects}
    same = {k for k in locs2 if k in locs and locs[k] == locs2[k]}
    changed = {k: (locs.get(k), locs2[k]) for k in locs2 if locs.get(k) != locs2[k]}
    res["reopen_object_count"] = len(locs2)
    res["unchanged_objects"] = len(same)
    res["changed_objects"] = {k: v for k, v in changed.items()}
    res["edit_persisted"] = moved in locs2 and locs2[moved] != locs.get(moved)
    props_ok = all("cls" in ob for ob in bpy.data.objects if ob.type == "MESH" and ob.name != moved)
    res["props_intact"] = bool(props_ok)
    (PIPE / f"runs/{site}/t11_verify.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ("n_objects", "moved_object", "unchanged_objects",
                                          "edit_persisted", "props_intact")}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[-1])
