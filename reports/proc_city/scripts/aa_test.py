import os, sys
import bpy
from mathutils import Vector
argv = sys.argv[sys.argv.index("--")+1:]
out = argv[0]
spp = int(argv[1]); den = argv[2] == "1"
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = spp
sc.cycles.use_denoising = den
sc.cycles.use_adaptive_sampling = False
sc.render.resolution_x = 700
sc.render.resolution_y = 480
sc.render.resolution_percentage = 100
sc.render.use_border = True
sc.render.use_crop_to_border = True
sc.render.border_min_x = 0.30
sc.render.border_max_x = 0.30 + 700/1800
sc.render.border_min_y = 1 - (0.55 + 520/1100)
sc.render.border_max_y = 1 - 0.55
cam = bpy.data.objects.get("cam_sw")
sc.camera = cam
sc.render.filepath = out
bpy.ops.render.render(write_still=True)
print("AA_OK", out, spp, den)
