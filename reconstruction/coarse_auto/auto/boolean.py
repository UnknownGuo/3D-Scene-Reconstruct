"""Unite body parts, keeping four tyres separate. Run inside isolated Blender."""

import json
from pathlib import Path

import bmesh
import bpy
import numpy as np

home = Path.cwd()
root = home / "tmp"


def asobj(n, V, F):
    me = bpy.data.meshes.new(n)
    me.from_pydata(V.tolist(), [], F.tolist())
    me.update()
    ob = bpy.data.objects.new(n, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def run(t, tag):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    d = json.loads((root / (t + ".in.json")).read_text())
    A = np.load(root / (t + ".in.npz"))
    obj = asobj("base", A["v0"], A["f0"])
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    left = []
    for r in d[1:]:
        i = r["id"]
        v = A["v%d" % i]
        f = A["f%d" % i]
        if r["volume"] < 1.0e-9:
            left.append((v, f))
            continue
        if tag == "snap":
            main = A["v0"]
            for axis in range(3):
                for frm, to in [
                    (v[:, axis].max(), main[:, axis].min()),
                    (v[:, axis].min(), main[:, axis].max()),
                ]:
                    if abs(frm - to) <= 1.0e-6:
                        v[v[:, axis] == frm, axis] = to
        b = asobj("union", v, f)
        mod = obj.modifiers.new("join", "BOOLEAN")
        mod.operation = "UNION"
        mod.solver = "EXACT"
        mod.object = b
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(b, do_unlink=True)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    # Merge only exact solver duplicates if the alternate mode is requested.
    if tag in ("weld", "snap"):
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=2.0e-6)
    bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method="BEAUTY", ngon_method="BEAUTY")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    V = np.array([x.co[:] for x in obj.data.vertices], "f")
    F = np.array([x.vertices[:] for x in obj.data.polygons], "i")
    for v, f in left:
        F = np.vstack([F, f + len(V)])
        V = np.vstack([V, v])
    print("BODY", t, len(V), len(F), len(left), flush=True)
    np.savez_compressed(root / (t + "." + tag + ".npz"), v=V, f=F)


for t in sorted(json.loads((home / "job.json").read_text())["assets"]):
    run(t, "snap")
