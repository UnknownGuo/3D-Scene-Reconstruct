import json, math, bpy
from mathutils import Vector
sc=bpy.context.scene
sc.render.engine="CYCLES"; sc.cycles.samples=16; sc.cycles.use_denoising=True
sc.render.resolution_x=1200; sc.render.resolution_y=1200
try:
    sc.view_settings.view_transform="AgX"; sc.view_settings.exposure=0.0
except Exception: pass
# 太阳
import mathutils
if not any(o.type=="LIGHT" for o in bpy.data.objects):
    ld=bpy.data.lights.new("s","SUN"); ld.energy=3.0
    lo=bpy.data.objects.new("s",ld); bpy.context.collection.objects.link(lo)
    lo.rotation_euler=(math.radians(35),0,math.radians(140))
cd=bpy.data.cameras.new("top"); cd.type="ORTHO"; cd.ortho_scale=520.0
cd.clip_start=1; cd.clip_end=4000
cam=bpy.data.objects.new("top",cd); bpy.context.collection.objects.link(cam); sc.camera=cam
cam.location=Vector((252.5,-11.5,600))
cam.rotation_euler=(0,0,0)
sc.render.filepath="renders/top_terra.png"
bpy.ops.render.render(write_still=True)
print("TOP_OK")
