"""Reopen final .blend in a fresh headless process. This script never saves the working scene."""

import hashlib
import json
import os
from pathlib import Path

import bpy
import numpy as np


def read(p):
    return json.loads(p.read_text())


def check(t, m):
    if not t:
        raise ValueError(m)


def lin(v):
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


cfg = read(Path(os.environ.get("SCENE_CONFIG", "configs/area_A.json")))
s = Path(os.environ.get("SCENE_WORK", "work")) / cfg["id"]
pk = read(s / "pack.json")
path = Path(bpy.data.filepath)
check(hashlib.sha256(path.read_bytes()).hexdigest() == pk["sha"], "wrong build")
sc = bpy.context.scene
obs = {o["object_id"]: o for o in sc.objects}
sheet = read(s / "evidence.json")
check(sc.unit_settings.system == "METRIC" and sc.unit_settings.scale_length == 1, "units")
check(
    len(bpy.data.texts) == len(bpy.data.libraries) == len(bpy.data.actions) == 0,
    "external or executable content",
)
check(not [i for i in bpy.data.images if i.filepath], "external images")
check(len(sc.objects) == len(obs) == len(pk["index"]) and set(obs) == set(pk["index"]), "object IDs")
origin = np.array(sc["local_origin_m"])
check(np.allclose(origin, pk["geometry"]), "origin")
templates = {}
groups = {}
sample = {}
faces = 0
vertex_count = 0
worst = 0.0
largest = ""
trees = 0
classes = set()
seen = set()
for k in ("buildings", "vehicles", "trees", "terrain", "levels"):
    rows = read(s / (k + ".json"))
    ar = np.load(s / (k + ".npz"))
    pts, tri = ar["v"], ar["f"]
    groups[k] = len(rows)
    for row in rows:
        key = row["id"]
        o = obs[key]
        m = o.data
        check(
            key not in seen
            and o.type == "MESH"
            and not o.hide_viewport
            and not o.hide_get()
            and not o.hide_select
            and o.visible_get(),
            "unselectable " + key,
        )
        seen.add(key)
        check(
            o["category"] == row["cat"]
            and o["group"] == k
            and o["tile"] == row["tile"]
            and len(o.users_collection) == 1,
            "bad metadata",
        )
        check(
            len(m.polygons) == row["nf"]
            and len(m.vertices) == row["nv"]
            and len(m.loops) == 3 * row["nf"],
            "mesh sizes " + key,
        )
        check(m.users == 1 or k == "vehicles", "unexpected shared geometry")
        ids = np.empty(3 * row["nf"], np.int32)
        m.loops.foreach_get("vertex_index", ids)
        j = row["f0"]
        check(np.array_equal(ids.reshape(-1, 3), tri[j : j + row["nf"]]), "triangle mismatches " + key)
        c = np.empty(3 * row["nv"], "f4")
        m.vertices.foreach_get("co", c)
        a = np.array(o.matrix_world)
        xyz = c.reshape(-1, 3) @ a[:3, :3].T + a[:3, 3] + origin
        i = row["v0"]
        diff = float(np.max(abs(xyz - pts[i : i + row["nv"]])))
        check(diff < 0.00024, "displaced geometry " + key + " " + str(diff))
        if diff > worst:
            worst = diff
            largest = key
        cls = row["cat"]
        classes.add(cls)
        check(
            len(m.materials) == 1
            and np.allclose(
                m.materials[0].diffuse_color[:3],
                [lin(x / 255) for x in sheet["colors"][cls]],
                atol=0.00001,
            ),
            "palette " + key,
        )
        if k == "terrain":
            check(o["地形来源"]==row["source"],"origin")
            if row["source"]!="baseline":
                check(o.users_collection[0].name.startswith({"closure":"09","nomesh":"10","display":"08"}.get(row["source"],"07" if row["uncertain"] else "06")),"visibility layer")
                check(list(o["区域编号"])==row["patches"],"region IDs")
        if k == "vehicles":
            z = row["kind"]
            templates.setdefault(z, m)
            check(templates[z] == m, "car was duplicated")
        if k == "trees":
            check([v.name for v in o.vertex_groups] == ["树冠", "根颈", "主干", "主枝"], "tree parts")
            check(o["stem_count"] == row["stem_count"], "tree support")
            trees += o["stem_count"]
        sample.setdefault(k, o)
        faces += row["nf"]
        vertex_count += row["nv"]
check(sc["revision"]=="area-preview-03-closure" and set(groups)=={"trees","terrain","vehicles","buildings","levels"},"missing layer")
check(seen == set(obs), "unexpected objects")
check(len(classes) == len(bpy.data.materials), "unexpected materials")
spaces = [a.spaces.active for w in bpy.data.screens for a in w.areas if a.type == "VIEW_3D"]
check(
    len(spaces) > 0
    and all(
        x.shading.type == "SOLID"
        and x.shading.color_type == "MATERIAL"
        and not x.shading.show_shadows
        and not x.shading.show_cavity
        and not x.overlay.show_overlays
        and x.region_3d.view_perspective == "ORTHO"
        for x in spaces
    ),
    "view mode",
)
# Translate one instance of each group, check no other transform changed, undo without saving.
for k, o in sample.items():
    before = {a["object_id"]: a.location.copy() for a in sc.objects}
    o.select_set(True)
    check(o.select_get(), "select " + k)
    o.location.x += 1.0
    bpy.context.view_layer.update()
    check(
        abs((o.location - before[o["object_id"]]).length - 1.0) < 0.0001
        and all(q == o or q.location == before[q["object_id"]] for q in sc.objects),
        "edit propagation",
    )
    o.location = before[o["object_id"]]
    o.select_set(False)
bpy.context.view_layer.update()
res = dict(
    sha=pk["sha"],
    objects=len(obs),
    triangles=faces,
    vertices=vertex_count,
    stems=trees,
    groups=groups,
    templates=len(templates),
    classes=len(classes),
    max_delta=worst,
    record=largest,
    edits=len(sample),
    views=len(spaces),
    blender=bpy.app.version_string,
    isolated=True,
)
(s / "reopen.json").write_text(json.dumps(res))
print("verified", res)
