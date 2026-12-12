import json, numpy as np, bpy
from mathutils import Matrix, Vector
from bpy_extras.object_utils import world_to_camera_view
d=json.load(open("poses_pick.json")); K=d["K"]["A"]
fx,fy,cx,cy=K[0],K[1],K[2],K[3]; W,H=8192,5460
fr=d["frames"][1]
R=np.array(fr["R"]); C=np.array(fr["C"])
B=json.load(open("buildings_split.json"))["buildings"]
tops=[[np.mean([p[0] for p in b["poly"]]), np.mean([p[1] for p in b["poly"]]), b["base_z"]+b["height"]] for b in B]
# 针孔参考
P=np.array(tops)-C; pc=P@R.T
ref=[]
for i in range(len(P)):
    if pc[i,2]>1:
        u=fx*pc[i,0]/pc[i,2]+cx; v=fy*pc[i,1]/pc[i,2]+cy
        if 0<u<W and 0<v<H: ref.append((i,u,v))
print("pinhole visible", len(ref))
sc=bpy.context.scene
sc.render.resolution_x=W//4; sc.render.resolution_y=H//4
cam_data=bpy.data.cameras.new("t"); cam_data.sensor_fit="HORIZONTAL"; cam_data.sensor_width=36
cam_data.lens=36*fx/W; cam_data.shift_x=(cx-W/2)/W; cam_data.shift_y=(H/2-cy)/H
cam=bpy.data.objects.new("t",cam_data); bpy.context.collection.objects.link(cam); sc.camera=cam
S=Matrix.Diagonal(Vector((1,-1,-1))).to_4x4()
Rt=Matrix([fr["R"][0],fr["R"][1],fr["R"][2]])
for name, Mrot in (("R^T S", Rt.transposed()@S.to_3x3()), ("R^T", Rt.transposed()),
                   ("R S", Rt@S.to_3x3()), ("R", Rt)):
    M=Mrot.to_4x4(); M.translation=Vector(fr["C"]); cam.matrix_world=M
    agree=0
    for (i,u,v) in ref[:10]:
        cu=world_to_camera_view(sc, cam, Vector(tops[i]))
        du=abs(cu.x*W-u); dv=abs((1-cu.y)*H-v)
        if du<200 and dv<200: agree+=1
    print(f"{name:8s} agree {agree}/10")
