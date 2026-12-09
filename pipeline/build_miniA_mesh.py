#!/usr/bin/env python3
"""Crop Terra Mesh blocks to the frozen mini-A bbox and write a single OBJ."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate3_vote import lean_obj

T="/home/guo/data3/mea_0910_data/丽水/1_原始数据/倾斜摄影_小区模型/models_高分辨率/pc/0/terra_obj"
S="/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
OUT=f"{S}/pilot_miniA_3d"
BBOX=[172.3,-10.1,248.3,42.9]; ZMIN=-125.0; ZMAX=-20.0
BLOCKS=["Block_+007_+004","Block_+007_+005","Block_+008_+004","Block_+008_+005"]

def main():
    os.makedirs(f"{OUT}/terra/MINIA",exist_ok=True)
    vv=[]; ff=[]; off=0; stats=[]
    for b in BLOCKS:
        V,F=lean_obj(f"{T}/{b}/{b}.obj")
        inside=((V[F][:,:,0]>=BBOX[0])&(V[F][:,:,0]<=BBOX[2])&
                (V[F][:,:,1]>=BBOX[1])&(V[F][:,:,1]<=BBOX[3])&
                (V[F][:,:,2]>=ZMIN)&(V[F][:,:,2]<=ZMAX)).all(1)
        Fs=F[inside]
        if len(Fs)==0:
            stats.append({"block":b,"faces":0}); continue
        used=np.unique(Fs)
        remap=np.full(len(V),-1,np.int64); remap[used]=np.arange(len(used))+off
        vv.append(V[used]); ff.append(remap[Fs]); off+=len(used)
        stats.append({"block":b,"faces":int(len(Fs)),"vertices":int(len(used)),
                      "bbox":[round(float(x),2) for x in V[used].min(0)]+[round(float(x),2) for x in V[used].max(0)]})
        print(b,len(Fs),len(used),flush=True)
    V=np.vstack(vv); F=np.vstack(ff).astype(np.int64)
    p=f"{OUT}/terra/MINIA/MINIA.obj"
    with open(p,"w") as f:
        for x,y,z in V: f.write(f"v {x:.4f} {y:.4f} {z:.4f}\n")
        for a,b,c in F: f.write(f"f {a+1} {b+1} {c+1}\n")
    meta={"bbox":BBOX,"zmin":ZMIN,"zmax":ZMAX,"blocks":BLOCKS,"block_stats":stats,
          "vertices":int(len(V)),"faces":int(len(F)),
          "mesh_bbox":[round(float(x),2) for x in V.min(0)]+[round(float(x),2) for x in V.max(0)],
          "obj":p,"note":"faces kept only if all three vertices are inside bbox; bbox has >=15m margin around the target building"}
    json.dump(meta,open(f"{OUT}/mesh_crop_meta.json","w"),ensure_ascii=False,indent=2)
    print("MINIA_MESH",json.dumps({k:meta[k] for k in ("vertices","faces","mesh_bbox")},ensure_ascii=False))

if __name__=="__main__": main()
