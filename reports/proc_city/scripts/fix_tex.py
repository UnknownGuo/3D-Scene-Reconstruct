import math
import os
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
TERRA = argv[0]
PREFIX = argv[1] if len(argv) > 1 else ""
VIEWS = (argv[2] if len(argv) > 2 else "sw,detail,ne,top").split(",")

idx = {}
for root, _, files in os.walk(TERRA):
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            idx[f] = os.path.join(root, f)
fixed = 0
for img in bpy.data.images:
    if img.type != "IMAGE":
        continue
    base = os.path.basename(img.filepath.replace("\\", "/"))
    if base in idx:
        img.filepath = idx[base]
        img.reload()
        fixed += 1
print("relinked", fixed, "of", len(bpy.data.images), flush=True)

sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = int(os.environ.get("HYB_SAMPLES", "24"))
sc.cycles.use_denoising = True
sc.render.resolution_x = 1800
sc.render.resolution_y = 1100
bpy.ops.wm.save_mainfile()

if PREFIX:
    cams = {o.name: o for o in bpy.data.objects if o.type == "CAMERA"}
    nm = {"sw": "cam_sw", "ne": "cam_ne", "top": "cam_top", "detail": "cam_detail"}
    for v in VIEWS:
        if nm.get(v) in cams:
            sc.camera = cams[nm[v]]
            sc.render.filepath = f"{PREFIX}_{v}.png"
            bpy.ops.render.render(write_still=True)
            print("rendered", sc.render.filepath, flush=True)
print("FIXTEX_OK")
