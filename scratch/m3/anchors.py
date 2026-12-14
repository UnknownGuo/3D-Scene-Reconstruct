"""Render diagnostic panels using the original COLMAP-to-local binding and distortion."""
from pathlib import Path
import csv
import json
import argparse
import cv2
import numpy as np

from common import load_config
from gate3_vote import camera_of


def render(xyz,frames,poses,photos,out,count=4):
    chosen = []
    for r in frames:
        if r["split"] not in ("train","val"):
            raise ValueError("use train or validation here")
        e=poses["frames"][r["filename"]]
        K,D,wh = camera_of(e,poses)
        C,R = np.array(e["C"]), np.array(e["R_wc"])
        xc = (xyz-C)@R.T
        mat=np.array([[K[0],0,K[2]],[0,K[1],K[3]],[0,0,1.]])
        uv=cv2.projectPoints(xc,np.zeros(3),np.zeros(3),mat,D)[0][:,0]
        if not np.all(xc[:,2]>0) or not np.all((uv>0)&(uv<wh)):
            continue
        rank=np.max(np.abs(uv/wh-.5))+.25*(1-abs(R[2,2]))
        chosen.append((rank,int(r['global_index']),r,uv,C))
    pick=[]
    for _,gi,r,uv,C in sorted(chosen):
        if any(np.linalg.norm(C-p)<25 for p in pick):
            continue
        im=cv2.imread(str(photos/r["relative_path"]),cv2.IMREAD_REDUCED_COLOR_4)
        h,w=im.shape[:2]
        photo=cv2.resize(im,(960,640),interpolation=cv2.INTER_AREA)
        for n,(u,v) in enumerate(uv/wh*np.array([960,640]),1):
            p=(round(u),round(v))
            cv2.drawMarker(photo,p,(10,40,255),cv2.MARKER_CROSS,18,3)
            cv2.putText(photo,str(n),(p[0]+7,p[1]-9),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2)
        cv2.putText(photo,r["split"]+" "+str(gi),(18,35),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)
        if not cv2.imwrite(str(out/f"view{len(pick)}.jpg"),photo):raise OSError(out)
        pick.append(C)
        if len(pick)==count:break
    if not pick:raise ValueError("no shared views")
    return len(pick)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("m2",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    project=load_config()["project"]
    poses=json.load(open(Path(project["stage1_sem"])/"gate3/poses_local.json"))["A"]
    reg=json.load(open(a.m2.parent/"m1/L1_region.json"))
    entry=json.load(open(a.m2/"input/L1_mesh_manifest.json"))["meshes"]["A"]
    tr=np.array(entry["transform"]["matrix"])
    xyz=np.array([[b["cx"],b["cy"],reg["ground"]+b["h"],1] for b in reg["L1"]["buildings"]])
    render((xyz@tr.T)[:,:3],list(csv.DictReader(open(a.m2/"input/L1_frames_aug.csv"))),
           poses,Path(project["photo_root"]),a.out)
    (a.out/"rx").mkdir(exist_ok=True)
    refs={r["stem"]:r for r in csv.DictReader(open(a.out.parent/"rf/city_meas_reference_long.csv"))}
    rx=np.array([[float(r["rx_"+k+"_m"]) for k in "xyz"] for _,r in sorted(refs.items())])
    render(rx,list(csv.DictReader(open(a.out.parent/"inputs/A.csv"))),poses,Path(project["photo_root"]),a.out/"rx")
