import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
POSES = argv[0]
OUT = argv[1]
W = int(argv[2]) if len(argv) > 2 else 1600
SPP = int(os.environ.get("FIN_SAMPLES", "128"))

d = json.load(open(POSES))
K_A = d["K"]["A"]
fx, fy, cx, cy = K_A[0], K_A[1], K_A[2], K_A[3]
SRC_W, SRC_H = 8192, 5460
H = int(round(W * SRC_H / SRC_W))

sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = SPP
sc.cycles.use_denoising = True
sc.render.resolution_x = W
sc.render.resolution_y = H
sc.render.resolution_percentage = 100
sc.render.film_transparent = False
try:
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = -1.9
except Exception:
    pass

cam_data = bpy.data.cameras.new("pose_cam")
cam_data.sensor_fit = "HORIZONTAL"
cam_data.sensor_width = 36.0
cam_data.lens = 36.0 * fx / SRC_W
cam_data.clip_start = 0.5
cam_data.clip_end = 8000.0
cam_data.shift_x = (cx - SRC_W / 2.0) / SRC_W
cam_data.shift_y = (SRC_H / 2.0 - cy) / SRC_H
cam = bpy.data.objects.new("pose_cam", cam_data)
bpy.context.collection.objects.link(cam)
sc.camera = cam

S = Matrix.Diagonal(Vector((1.0, -1.0, -1.0))).to_4x4()
os.makedirs(OUT, exist_ok=True)
rows = []
for fr in d["frames"]:
    R = Matrix([fr["R"][0], fr["R"][1], fr["R"][2]])
    C = Vector(fr["C"])
    M = (R.transposed() @ S.to_3x3()).to_4x4()
    M.translation = C
    cam.matrix_world = M
    name = os.path.splitext(fr["file"])[0]
    path = os.path.join(OUT, name + ".png")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    rows.append(dict(file=fr["file"], split=fr["split"], render=path))
    print("rendered", path, flush=True)

json.dump(rows, open(os.path.join(OUT, "renders.json"), "w"), indent=1)
print("POSE_RENDER_OK", len(rows))
