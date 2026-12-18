#!/usr/bin/env python3
"""T11: build the lightweight editable .blend for one site.

Layers (separate collections, per the T03 addendum contract):
  Terrain.Observed / Terrain.Inferred / Terrain.Placeholder / Terrain.Unknown
  Water.Observed / Water.Inferred
  Objects.Building / Objects.Tree / Objects.Vehicle
Every object carries custom properties: cls, geom_source, obj_id, evidence.
Same-class objects share one material (seven-class palette).
Local metric origin = block corner (grid gx0,gy0), metres, Z-up.
Run: blender -b -P t11_build.py -- <site>
"""
import json, sys
from pathlib import Path
import numpy as np

PIPE = Path.home() / "data3/3D-Reconstruction/pipeline"
PALETTE = {  # macro7 rgb
    1: (0.86, 0.24, 0.24), 2: (0.35, 0.35, 0.38), 3: (0.16, 0.55, 0.20),
    4: (0.45, 0.70, 0.30), 5: (0.62, 0.50, 0.34), 6: (0.20, 0.40, 0.80),
    7: (0.90, 0.78, 0.24)}
WATER_C = (0.16, 0.35, 0.75)


def main(site):
    import bpy
    dtm = np.load(PIPE / f"runs/{site}/t09_dtm.npz")
    Z, SRC, gx0, gy0, GRID = dtm["z"], dtm["src"], int(dtm["gx0"]), int(dtm["gy0"]), float(dtm["grid"])
    H, W = Z.shape
    try:
        w = np.load(PIPE / f"runs/{site}/t08_fused_raster.npz")
        WR = w["raster"]
    except FileNotFoundError:
        WR = None
    objs = json.loads((PIPE / f"runs/{site}/t10_objects.json").read_text())
    frz = json.loads((PIPE / f"runs/{site}/freeze/freeze_v1.json").read_text())
    rect = frz.get("rect_xy_m") or frz.get("rect_xy_m_audit_frame")
    OX, OY = rect[0], rect[2]  # local origin

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"

    def mat(name, rgb):
        # EEVEE flat: emission shader; palette values are display-referred
        # so convert to linear (sRGB approx power 2.2) before feeding.
        lin = tuple(max(0.0, min(1.0, c)) ** 2.2 for c in rgb)
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bs = m.node_tree.nodes.get("Principled BSDF")
        em = m.node_tree.nodes.new("ShaderNodeEmission")
        em.inputs[0].default_value = (*lin, 1.0)
        em.inputs[1].default_value = 1.0
        m.node_tree.links.new(
            em.outputs[0],
            m.node_tree.nodes["Material Output"].inputs[0])
        if bs:
            bs.inputs[0].default_value = (*lin, 1.0)
        return m

    def collection(name, parent=None):
        c = bpy.data.collections.new(name)
        (parent or scene.collection).children.link(c)
        return c

    def add_mesh(coll, name, verts, faces, m, props):
        me = bpy.data.meshes.new(name)
        me.from_pydata([(v[0] - OX, v[1] - OY, v[2]) for v in verts], [], faces)
        me.update()
        ob = bpy.data.objects.new(name, me)
        ob.data.materials.append(m)
        for k, v in props.items():
            ob[k] = v
        coll.objects.link(ob)
        return ob

    # --- terrain grid quads (observed/inferred, per-cell semantic colour) ---
    import numpy as _np
    Lv = _np.load(str(PIPE / f"runs/{site}/t07_r4/vote/labels.npz"))
    cls_, vw_ = Lv["point_class"], Lv["point_views"]
    fusedq = PIPE / f"runs/{site}/t06_r1/from5090/fused.ply"
    if not fusedq.exists():
        fusedq = PIPE / f"runs/{site}/t06_r1/fused.ply"
    with open(fusedq, "rb") as _f:
        _lines = []
        while True:
            _ln = _f.readline().decode().strip()
            _lines.append(_ln)
            if _ln == "end_header":
                break
        _nv = int([l for l in _lines if l.startswith("element vertex")][0].split()[-1])
        _dt = _np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                         ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                         ("r", "u1"), ("g", "u1"), ("b", "u1")])
        _a = _np.frombuffer(_f.read(_nv * _dt.itemsize), dtype=_dt)
    _xyz = _np.stack([_a["x"], _a["y"], _a["z"]], 1)
    _sel = _np.logical_and.reduce([_xyz[:, 0] >= (gx0) * GRID, _xyz[:, 0] < (gx0 + W) * GRID,
                                   _xyz[:, 1] >= (gy0) * GRID, _xyz[:, 1] < (gy0 + H) * GRID])
    _gx = _np.clip((_xyz[_sel, 0] / GRID).astype(int) - gx0, 0, W - 1)
    _gy = _np.clip((_xyz[_sel, 1] / GRID).astype(int) - gy0, 0, H - 1)
    semcnt = _np.zeros((H, W, 8), _np.uint32)
    _np.add.at(semcnt, (_gy, _gx, cls_[_sel]), 1)
    semgrid = _np.argmax(semcnt, axis=2)
    Zm = _np.where(_np.isfinite(Z), Z, 0)

    def semgroup(c):
        return "veg" if c in (3, 4) else ("hard" if c in (2, 5) else "base")

    for srccode, cname in ((1, "Terrain.Observed"), (2, "Terrain.Inferred")):
        buckets = {"veg": ([], []), "hard": ([], []), "base": ([], [])}
        for gy in range(H - 1):
            for gx in range(W - 1):
                if SRC[gy, gx] != srccode or SRC[gy + 1, gx] != srccode:
                    continue
                if SRC[gy, gx + 1] != srccode or SRC[gy + 1, gx + 1] != srccode:
                    continue
                verts, faces = buckets[semgroup(int(semgrid[gy, gx]))]
                quad = []
                for (dx, dy) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    k = (gy + dy) * W + (gx + dx)
                    px = (gx0 + gx + dx) * GRID
                    py = (gy0 + gy + dy) * GRID
                    verts.append((px, py, float(Zm[gy + dy, gx + dx])))
                    quad.append(len(verts) - 1)
                faces.append(quad)
        for grp, col in (("veg", (0.16, 0.55, 0.20)), ("hard", (0.35, 0.35, 0.38)), ("base", None)):
            verts, faces = buckets[grp]
            if not faces:
                continue
            if col is None:
                col = (0.30, 0.31, 0.33) if srccode == 1 else (0.42, 0.44, 0.46)
            sub = collection(f"{cname}.{grp}" if grp != "base" else cname)
            m = mat(f"{cname}.{grp}", col)
            add_mesh(sub, f"{cname}.{grp}", verts, faces, m,
                     {"cls": "terrain", "geom_source": "observed" if srccode == 1 else "inferred",
                      "sem_group": grp})
            print(f"  {cname}.{grp}: {len(faces)} quads")

    # --- water planes (observed=1 / inferred=2 cells) at body level ---
    if WR is not None:
        rep = json.loads((PIPE / f"runs/{site}/t08_fuse_report.json").read_text())
        level = rep["level_m"]
        wgx0, wgy0 = int(w["gx0"]), int(w["gy0"])
        wh, ww = WR.shape
        for code, cname in ((1, "Water.Observed"), (2, "Water.Inferred")):
            coll = collection(cname)
            m = mat(cname, WATER_C if code == 1 else (0.35, 0.55, 0.85))
            verts, faces, idx = [], [], {}
            for gy in range(wh - 1):
                for gx in range(ww - 1):
                    if WR[gy, gx] != code or WR[gy + 1, gx] != code:
                        continue
                    if WR[gy, gx + 1] != code or WR[gy + 1, gx + 1] != code:
                        continue
                    quad = []
                    for (dx, dy) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        k = (gy + dy) * ww + (gx + dx)
                        if k not in idx:
                            idx[k] = len(verts)
                            verts.append(((wgx0 + gx + dx) * GRID, (wgy0 + gy + dy) * GRID, level))
                        quad.append(idx[k])
                    faces.append(quad)
            if faces:
                add_mesh(coll, cname, verts, faces, m,
                         {"cls": "water", "geom_source": "observed" if code == 1 else "inferred",
                          "level_m": level})
                print(f"  {cname}: {len(faces)} quads level={level:.2f}")

    # --- objects ---
    import numpy as _np
    collB = collection("Objects.Building")
    mB = mat("building", PALETTE[1])
    for b in objs.get("buildings", []):
        if "mask_hex" not in b:
            continue
        x0c, y0c = b["mask_cells_xy0"]
        mw, mh = b["mask_w"], b["mask_h"]
        bits = _np.unpackbits(_np.frombuffer(bytes.fromhex(b["mask_hex"]), _np.uint8))[:mh * mw].reshape(mh, mw).astype(bool)
        gnd = b["ground_z"] if b["ground_z"] is not None else 0.0
        roof = b["roof_z"]
        verts, faces = [], []
        idx = {}

        def vid(gx, gy, z):
            k = (gx, gy, round(z, 2))
            if k not in idx:
                idx[k] = len(verts)
                verts.append((x0c + gx * GRID, y0c + gy * GRID, z))
            return idx[k]

        for yy in range(mh):
            for gx in range(mw):
                if not bits[yy, gx]:
                    continue
                # roof quad
                q = [vid(gx, yy, roof), vid(gx + 1, yy, roof),
                     vid(gx + 1, yy + 1, roof), vid(gx, yy + 1, roof)]
                faces.append(q)
                # rim walls where the neighbour cell is outside the mask
                for (dx, dy), (c0, c1) in (((0, -1), (vid(gx, yy, roof), vid(gx + 1, yy, roof))),
                                           ((0, 1), (vid(gx + 1, yy + 1, roof), vid(gx, yy + 1, roof))),
                                           ((-1, 0), (vid(gx, yy + 1, roof), vid(gx, yy, roof))),
                                           ((1, 0), (vid(gx + 1, yy + 1, roof), vid(gx + 1, yy, roof)))):
                    nx_, ny_ = gx + dx, yy + dy
                    inside = 0 <= nx_ < mw and 0 <= ny_ < mh and bits[ny_, nx_]
                    if not inside:
                        # wall: (roof0, roof1, ground1, ground0)
                        pa, pc = c0, c1
                        ga = len(verts); verts.append((verts[pa][0], verts[pa][1], gnd))
                        gc = len(verts); verts.append((verts[pc][0], verts[pc][1], gnd))
                        faces.append([pa, pc, gc, ga])
        ob = add_mesh(collB, b["id"], verts, faces, mB,
                      {"cls": "building", "geom_source": "inferred", "obj_id": b["id"],
                       "height_m": b.get("height_m"), "n_points": b["n_points"]})
    collT = collection("Objects.Tree")
    mT = mat("tree", PALETTE[3])
    for t in objs.get("trees", []):
        cx, cy = t["centre_xy"]
        r = max(0.5, t["crown_r_m"])
        top, base = t["crown_top_z"], t["crown_base_z"]
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(cx - OX, cy - OY, (top + base) / 2))
        ob = bpy.context.active_object
        ob.scale = (r, r, max(0.3, (top - base) / 2))
        ob.name = t["id"]
        ob.data.materials.append(mT)
        ob["cls"] = "woody_vegetation"; ob["geom_source"] = "inferred"; ob["obj_id"] = t["id"]
        collT.objects.link(ob)
        bpy.context.scene.collection.objects.unlink(ob)
        g = t.get("ground_z")
        if g is not None:
            bpy.ops.mesh.primitive_cylinder_add(radius=0.15, depth=max(0.2, base - g),
                                                 location=(cx - OX, cy - OY, g + max(0.2, base - g) / 2))
            tr = bpy.context.active_object
            tr.name = t["id"] + "_trunk"
            tr["cls"] = "woody_vegetation"; tr["geom_source"] = "placeholder"
            tr.data.materials.append(mT)
            collT.objects.link(tr)
            bpy.context.scene.collection.objects.unlink(tr)
    collV = collection("Objects.Vehicle")
    mV = mat("vehicle", PALETTE[7])
    for v in objs.get("vehicles", []):
        cx, cy = v["centre_xy"]
        L_, Wd, Hh = v["size_m"]
        zbot = v["bottom_z"]
        import math
        yaw = math.radians(v["yaw_deg"])
        bpy.ops.mesh.primitive_cube_add(size=1, location=(cx - OX, cy - OY, zbot + Hh / 2))
        ob = bpy.context.active_object
        ob.scale = (max(0.8, L_), max(0.8, Wd), max(0.5, Hh))
        ob.rotation_euler[2] = yaw
        ob.name = v["id"]
        ob.data.materials.append(mV)
        ob["cls"] = "vehicle"; ob["geom_source"] = "inferred"; ob["obj_id"] = v["id"]
        ob["kind"] = v["kind"]; ob["hover_m"] = v.get("hover_m")
        collV.objects.link(ob)
        bpy.context.scene.collection.objects.unlink(ob)

    out = PIPE / f"runs/{site}/t11_{site}_coarse.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    import os
    print(f"[{site}] saved {out} ({os.path.getsize(out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[-1])
