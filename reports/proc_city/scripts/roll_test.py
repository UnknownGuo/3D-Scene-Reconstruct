import json, math, bpy, os
from mathutils import Matrix, Vector
d=json.load(open("poses_pick.json")); K=d["K"]["A"]
fx,fy,cx,cy=K[0],K[1],K[2],K[3]; W,H=8192,5460
sc=bpy.context.scene
sc.render.engine="CYCLES"; sc.cycles.samples=24; sc.cycles.use_denoising=True
sc.render.resolution_x=600; sc.render.resolution_y=400; sc.cycles.max_bounces=3
try:
    sc.view_settings.view_transform="AgX"; sc.view_settings.exposure=-1.9
except Exception: pass
cd=bpy.data.cameras.new("c"); cd.sensor_fit="HORIZONTAL"; cd.sensor_width=36
cd.lens=36*fx/W; cd.shift_x=(cx-W/2)/W; cd.shift_y=(H/2-cy)/H
cd.clip_start=0.5; cd.clip_end=8000
cam=bpy.data.objects.new("c",cd); bpy.context.collection.objects.link(cam); sc.camera=cam
S=Matrix.Diagonal(Vector((1,-1,-1))).to_3x3()
fr=d["frames"][1]; R=Matrix([fr["R"][0],fr["R"][1],fr["R"][2]]); C=Vector(fr["C"])
base=R.transposed()@S
for deg in (0,90,-90,180):
    Rz=Matrix.Rotation(math.radians(deg),3,'Z')
    M=(base@Rz).to_4x4(); M.translation=C; cam.matrix_world=M
    sc.render.filepath=f"renders/roll_{deg}.png"
    bpy.ops.render.render(write_still=True)
    print("roll",deg,"done",flush=True)
print("ROLL_OK")
