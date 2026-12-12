import os
import sys

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
PREFIX = argv[0]
VIEWS = (argv[1] if len(argv) > 1 else "sw").split(",")
SAMPLES = int(os.environ.get("FIN_SAMPLES", "192"))
HALF = float(os.environ.get("HYB_HALF", "145"))

sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
sc.cycles.diffuse_bounces = 3
sc.cycles.glossy_bounces = 3
sc.render.film_transparent = False
try:
    sc.view_settings.view_transform = "AgX"
except Exception:
    sc.view_settings.view_transform = "Filmic"
sc.view_settings.look = "None"
sc.view_settings.exposure = -1.9

# Terra 摄影测量块不投影：锯齿阴影来自其粗网格轮廓
for o in bpy.data.objects:
    if o.type == "MESH" and o.name.startswith("Block"):
        o.visible_shadow = False
        print("no-shadow", o.name, flush=True)

# 太阳：只保留一盏，软化 + 降强度
suns = [o for o in bpy.data.objects if o.type == "LIGHT" and o.data.type == "SUN"]
print("suns before", len(suns), [round(o.data.energy, 2) for o in suns], flush=True)
for o in suns[1:]:
    bpy.data.objects.remove(o, do_unlink=True)
if suns:
    s0 = suns[0]
    s0.data.angle = np.radians(7.0)
    s0.data.energy = 1.0
    s0.data.color = (1.0, 0.96, 0.90)

# 世界：天空渐变
w = sc.world or bpy.data.worlds.new("World")
sc.world = w
w.use_nodes = True
nt = w.node_tree
for n in list(nt.nodes):
    if n.type != "OUTPUT_WORLD":
        nt.nodes.remove(n)
out = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
sky = nt.nodes.new("ShaderNodeTexSky")
sky.sky_type = "MULTIPLE_SCATTERING"
sky.sun_elevation = np.radians(42)
sky.sun_rotation = np.radians(150)
try:
    sky.sun_intensity = 0.35
except Exception:
    pass
try:
    sky.air_density = 1.2
except Exception:
    pass

bg = nt.nodes.new("ShaderNodeBackground")
bg.inputs["Strength"].default_value = 1.0
nt.links.new(sky.outputs[0], bg.inputs["Color"])
nt.links.new(bg.outputs[0], out.inputs["Surface"])

cx, cy, z0c, half = 252.5, -11.5, -112.0, HALF
pos = {
    "sw": ((cx + 0.9 * half, cy - 1.25 * half, z0c + 0.95 * half), (cx, cy, z0c + 5)),
    "ne": ((cx - 0.95 * half, cy + 1.25 * half, z0c + 0.95 * half), (cx, cy, z0c + 5)),
    "top": ((cx + 0.001, cy, z0c + 2.4 * half), (cx, cy, z0c)),
    "detail": ((cx + 0.85 * 0.62 * half, cy - 1.15 * 0.62 * half, z0c + 0.42 * half), (cx, cy, z0c + 15)),
}
for k, (pp, tt) in pos.items():
    cam = bpy.data.objects.get("cam_" + k)
    if cam:
        cam.location = Vector(pp)
        cam.rotation_euler = (Vector(tt) - Vector(pp)).to_track_quat("-Z", "Y").to_euler()

bpy.ops.wm.save_mainfile()
for vw in VIEWS:
    cam = bpy.data.objects.get("cam_" + vw)
    if not cam:
        continue
    sc.camera = cam
    sc.render.filepath = f"{PREFIX}_{vw}.png"
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath, flush=True)
print("FINISH_OK")
