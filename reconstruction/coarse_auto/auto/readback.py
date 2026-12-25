"""Read actual saved meshes, attributes and layer memberships in a new Blender process."""

import hashlib
import json
from pathlib import Path

import bpy
import numpy as np

p = json.loads(Path("plan.json").read_text())
want = p["objects"]
alt = dict(np.load("plan.npz"))
file = Path("model.blend").resolve()
bpy.ops.wm.open_mainfile(filepath=str(file), load_ui=False, use_scripts=False)
c = bpy.context
c.view_layer.update()
sc = c.scene
assert not bpy.data.libraries and not any(t.use_module for t in bpy.data.texts)
assert sc["lock"] == p["lock"] and sc["site"] == p["site"]
assert sc.unit_settings.system == "METRIC" and sc.unit_settings.scale_length == 1.0
assert np.array_equal(sc["offset"], p["offset"])
assert [v.name for v in sc.view_layers] == p["layers"]
meta = {}
out = {}
layers = []
mismatch = []
maxerr = 0.0
for i, vl in enumerate(sc.view_layers, 1):
    vl.update()
    ids = sorted(o["uid"] for o in vl.objects if o.type == "MESH")
    assert ids == sorted(k for k, r in want.items() if i in r["layers"])
    layers.append(ids)
for ob in sorted(sc.objects, key=lambda x: x.name):
    if ob.type != "MESH":
        continue
    k = ob["uid"]
    g = ob["group"]
    r = want[k]
    assert ob.name == k and not ob.modifiers and k not in meta
    assert bool(ob["em_eligible"]) == (k in layers[1])
    d = {
        a: ob[a]
        for a in ("uid", "parent_id", "role", "cls", "variant", "source", "status", "group")
    }
    assert all(d[a] == r[a] for a in d)
    assert json.loads(ob["detail_json"]) == r["detail"]
    assert json.loads(ob["frame_ids"]) == r["frame_index"]
    assert r["source"] in ("observed", "inferred", "placeholder", "unknown")
    if k in layers[1]:
        assert r["variant"] in ("core", "common") and r["source"] in ("observed", "inferred")
    m = ob.data
    M = np.array(ob.matrix_world)

    def get(seq, prop, shape, dtype="i"):
        a = np.empty(shape, dtype)
        seq.foreach_get(prop, a.ravel())
        return a

    v = get(m.vertices, "co", (len(m.vertices), 3), "f")
    assert len(m.loops) == 3 * len(m.polygons)
    f = get(m.loops, "vertex_index", (len(m.polygons), 3))
    mat = get(m.polygons, "material_index", len(f))
    aw = {"v": v, "f": f, "mat": mat}
    for attr in p["meshes"][g]["attributes"]:
        field = m.attributes["auto_" + attr]
        assert field.domain == "FACE"
        aw[attr] = get(field.data, "value", len(f))
    for a, x in aw.items():
        assert np.array_equal(x, alt[g + "_" + a]), (k, a)
        out[k + "_" + a] = x
    assert np.array_equal([a.name for a in m.materials], list(p["palette"]))
    R = np.asarray(r["M"])
    err = np.linalg.norm(v @ (R[:3, :3] - M[:3, :3]).T + R[:3, 3] - M[:3, 3], axis=1).max()
    maxerr = max(maxerr, err)
    assert err < 0.00005 and np.linalg.det(M[:3, :3]) > 0, (k, err)
    d.update(
        M=M.tolist(),
        frame_index=r["frame_index"],
        detail=r["detail"],
        mesh=m.name,
        vertices=len(v),
        triangles=len(f),
        attributes=p["meshes"][g]["attributes"],
    )
    meta[k] = d
assert set(meta) == set(want)


def dump(name, value):
    Path(name).write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False))


dump("readback.json", meta)
dump("readlayers.json", layers)
np.savez_compressed("readback.npz", **out)
stats = dict(
    blender=bpy.app.version_string,
    objects=len(meta),
    layers=[len(q) for q in layers],
    max_world_rounding_m=float(maxerr),
    independent_mesh_arrays=len(out),
    external_libraries=0,
    sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
)
dump("blender_check.json", stats)
print("REOPENED", stats)
