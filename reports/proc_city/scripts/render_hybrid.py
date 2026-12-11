import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
PREFIX = argv[0]
VIEWS = (argv[1] if len(argv) > 1 else "sw,ne,detail").split(",")
HALF = float(os.environ.get("HYB_HALF", "145"))

sc = bpy.context.scene

# base plane under everything
if "base_plane" not in bpy.data.objects:
    bpy.ops.mesh.primitive_plane_add(size=4000, location=(252.5, -11.5, -116.5))
    pl = bpy.context.object
    pl.name = "base_plane"
    m = bpy.data.materials.new("base_ground")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.34, 0.33, 0.30, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 2.0
    pl.data.materials.append(m)

sc.render.engine = "CYCLES"
sc.cycles.samples = int(os.environ.get("HYB_SAMPLES", "28"))
sc.cycles.use_denoising = True
sc.render.resolution_x = 1800
sc.render.resolution_y = 1100
sc.view_settings.view_transform = "AgX"

cx, cy, z0 = 252.5, -11.5, -112.0
half = HALF
cams = {o.name: o for o in bpy.data.objects if o.type == "CAMERA"}
pos = {
    "sw": ((cx + 0.9 * half, cy - 1.25 * half, z0 + 0.95 * half), (cx, cy, z0 + 5)),
    "ne": ((cx - 0.95 * half, cy + 1.25 * half, z0 + 0.95 * half), (cx, cy, z0 + 5)),
    "top": ((cx + 0.001, cy, z0 + 2.4 * half), (cx, cy, z0)),
    "detail": ((cx + 0.85 * 0.62 * half, cy - 1.15 * 0.62 * half, z0 + 0.42 * half), (cx, cy, z0 + 15)),
}
for v in VIEWS:
    cam = cams.get("cam_" + v)
    if not cam:
        continue
    p, t = pos[v]
    cam.location = Vector(p)
    cam.rotation_euler = (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    sc.render.filepath = f"{PREFIX}_{v}.png"
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath, flush=True)
bpy.ops.wm.save_mainfile()
print("HYBRID_RENDER_OK")
