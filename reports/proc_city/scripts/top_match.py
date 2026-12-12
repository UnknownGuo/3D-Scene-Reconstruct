import bpy, math
from mathutils import Vector
import numpy as np
d=np.load("ground.npz")
x0,y0,cell,nx,ny=float(d["x0"]),float(d["y0"]),float(d["cell"]),int(d["nx"]),int(d["ny"])
cx, cy = x0+nx*cell/2, y0+ny*cell/2
sc=bpy.context.scene
sc.render.engine="CYCLES"; sc.cycles.samples=16; sc.cycles.use_denoising=True
sc.render.resolution_x=nx; sc.render.resolution_y=ny
sc.render.resolution_percentage=100
try:
    sc.view_settings.view_transform="AgX"; sc.view_settings.exposure=0.0
except Exception: pass
if not any(o.type=="LIGHT" for o in bpy.data.objects):
    ld=bpy.data.lights.new("s","SUN"); ld.energy=3.5
    lo=bpy.data.objects.new("s",ld); bpy.context.collection.objects.link(lo)
    lo.rotation_euler=(math.radians(40),0,math.radians(140))
cd=bpy.data.cameras.new("top"); cd.type="ORTHO"
cd.ortho_scale=nx*cell   # 宽度 = 栅格 x 跨度
cd.clip_start=1; cd.clip_end=5000
cam=bpy.data.objects.new("top",cd); bpy.context.collection.objects.link(cam); sc.camera=cam
cam.location=Vector((cx,cy,600)); cam.rotation_euler=(0,0,0)
sc.render.filepath="renders/top_terra_match.png"
bpy.ops.render.render(write_still=True)
print("MATCH_OK", nx, ny, round(cx,1), round(cy,1), round(nx*cell,1))
