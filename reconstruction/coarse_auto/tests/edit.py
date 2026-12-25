"""Continuity/editability test. Make and reopen separate copies, never save to delivered files."""

import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np

main, tmp = map(lambda p: Path(p).resolve(), sys.argv[sys.argv.index("--") + 1 :])
tmp.mkdir(parents=True, exist_ok=True)
t = json.loads((main / "COMPLETE.json").read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def coords(ob):
    v = np.empty((len(ob.data.vertices), 3), "f")
    ob.data.vertices.foreach_get("co", v.ravel())
    return v


def objects():
    return {ob["uid"]: ob for ob in bpy.context.scene.objects if ob.type == "MESH"}


records = {}
for name, item in t["scenes"].items():
    p = main / item["model"]
    assert sha(p) == item["blender"]["sha256"]
    bpy.ops.wm.open_mainfile(filepath=str(p), use_scripts=False)
    bpy.context.preferences.filepaths.save_version = 0
    assert bpy.context.scene.view_layers[0].name.startswith("01")
    assert not bpy.data.libraries
    assert bpy.data.texts.get("00 使用说明")
    ob = objects()
    keys = {}
    for u, t0 in sorted(ob.items()):
        role = t0["role"]
        if role == "vehicle":
            role += "_" + json.loads(t0["detail_json"])["template"]
        if role == "wall":
            role += "_" + t0["variant"]
        if role == "ground":
            role += "_" + t0["source"]
        if role not in keys:
            keys[role] = u
    change = set(keys.values())
    before = {k: coords(v) for k, v in ob.items()}
    protected = 0
    for u in change:
        o = ob[u]
        if o.data.users > 1:
            protected += 1
            o.data = o.data.copy()
        o.data.vertices[0].co[2] += 0.125
        o.data.update()
        o["isolated_test"] = True
    bpy.context.view_layer.update()
    dst = tmp / (name + ".edit.blend")
    assert not dst.exists()
    bpy.ops.wm.save_as_mainfile(
        filepath=str(dst), compress=True, check_existing=False, relative_remap=False
    )
    bpy.ops.wm.open_mainfile(filepath=str(dst), use_scripts=False, load_ui=False)
    check = objects()
    assert set(check) == set(before)
    for u, o in check.items():
        v = before[u].copy()
        if u in change:
            v[0, 2] += 0.125
            assert o["isolated_test"] and o.data.users == 1, u
        assert np.array_equal(v, coords(o)), u
    assert sha(p) == item["blender"]["sha256"]
    records[name] = dict(
        selected=keys,
        edits=len(keys),
        shared_made_single_user=protected,
        unaffected=len(before) - len(keys),
        original_unchanged=True,
    )
    print(name, len(keys), protected, flush=True)
(tmp / "edit.json").write_text(json.dumps(records, indent=1))
print("EDIT REOPEN OK")
