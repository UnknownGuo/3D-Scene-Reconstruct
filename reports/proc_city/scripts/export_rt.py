#!/usr/bin/env python3
"""Dump the procedural city to per-material PLYs + a Sionna 2.2.0 scene XML."""
import json
import os
import sys

import bpy
import numpy as np

OUT = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "/tmp/rt"
os.makedirs(f"{OUT}/meshes", exist_ok=True)

GROUPS = {
    "itu_concrete": ("wall_plaster", "wall_warm", "plinth_stone", "balcony_slab",
                     "balcony_parapet", "roof_membrane", "roof_equipment", "asphalt",
                     "pavement", "sports_court"),
    "itu_glass": ("glass_window", "glass_railing"),
    "itu_metal": ("metal_rail", "car_paint_1", "car_paint_2", "car_paint_3", "car_paint_4", "car_paint_5"),
    "itu_wood": ("tree_canopy", "tree_canopy2", "tree_trunk"),
    "itu_medium_dry_ground": ("grass", "grass_dark"),
    "itu_very_dry_ground": ("bare_soil", "farmland"),
    "itu_water": ("water",),
}

verts_all = {}
faces_all = {}
for g in GROUPS:
    verts_all[g] = []
    faces_all[g] = []


def write_ply(path, V, F):
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(V)}\n".encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(F)}\n".encode())
        f.write(b"property list uchar int vertex_indices\n")
        f.write(b"end_header\n")
        f.write(np.asarray(V, np.float32).tobytes())
        idx = np.asarray(F, np.int32)
        dt = np.dtype([("n", "u1"), ("v", "<i4", (3,))])
        data = np.empty(len(idx), dt)
        data["n"] = 3
        data["v"] = idx
        f.write(data.tobytes())


total_f = 0
for ob in bpy.data.objects:
    if ob.type != "MESH":
        continue
    me = ob.data
    me.calc_loop_triangles()
    names = [m.name for m in me.materials]
    mw = ob.matrix_world
    for tri in me.loop_triangles:
        mi = me.polygons[tri.polygon_index].material_index
        nm = names[mi] if mi < len(names) else ""
        grp = next((g for g, lst in GROUPS.items() if nm in lst), None)
        if grp is None:
            continue
        base = len(verts_all[grp])
        for vi in tri.vertices:
            co = mw @ me.vertices[vi].co
            verts_all[grp].append((co.x, co.y, co.z))
        faces_all[grp].append((base, base + 1, base + 2))
        total_f += 1

rows = []
for g, vs in verts_all.items():
    if not vs:
        continue
    V = np.asarray(vs, np.float64)
    # 子网格内顶点去重（焊接）
    key = np.round(V / 1e-4).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    first = np.full(len(uniq), -1, np.int64)
    order = np.arange(len(inv))
    for idx, u in zip(order, inv):
        if first[u] < 0:
            first[u] = idx
    vv = V[first]
    F = inv.reshape(-1, 3).astype(np.int64)
    p = f"{OUT}/meshes/{g}.ply"
    write_ply(p, vv, F)
    area = float(np.sum(np.linalg.norm(np.cross(
        np.asarray(vv)[F[:, 1]] - np.asarray(vv)[F[:, 0]],
        np.asarray(vv)[F[:, 2]] - np.asarray(vv)[F[:, 0]]), axis=1) / 2))
    rows.append(dict(submesh=g, faces=int(len(F)), vertices=len(vv), area_m2=round(area, 1),
                     file=f"meshes/{g}.ply"))
    print("wrote", p, len(F), "faces", round(os.path.getsize(p) / 1e6, 1), "MB", flush=True)

with open(f"{OUT}/city_scene.xml", "w") as f:
    f.write('<scene version="3.0.0">\n')
    for r in rows:
        g = r["submesh"]
        f.write(f'  <!-- {g}: {r["faces"]} faces, {r["area_m2"]} m2 -->\n')
        f.write(f'  <shape type="ply" id="sm_{g}">\n')
        f.write(f'    <string name="filename" value="{r["file"]}"/>\n')
        if g == "itu_water":
            f.write('    <bsdf type="radio-material" id="mat-water_placeholder">\n'
                    '      <float name="relative_permittivity" value="78.0"/>\n'
                    '      <float name="conductivity" value="1.0"/>\n'
                    '    </bsdf>\n')
        else:
            itu = g.replace("itu_", "")
            f.write(f'    <bsdf type="itu-radio-material" id="mat-{g}">'
                    f'<string name="type" value="{itu}"/></bsdf>\n')
        f.write('  </shape>\n')
    f.write('</scene>\n')

json.dump(dict(submeshes=rows, total_faces=total_f,
               source="procedural C2D city (build_city.py)"), open(f"{OUT}/manifest.json", "w"),
          ensure_ascii=False, indent=1)
print("EXPORT_OK", total_f)
