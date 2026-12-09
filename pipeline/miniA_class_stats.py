#!/usr/bin/env python3
"""Class face counts/ratios and areas for the mini-A vote output."""
import csv,json,os,sys
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from gate3_vote import lean_obj
S="/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"; OUT=f"{S}/pilot_miniA_3d"
def main():
    attr=np.load(f"{OUT}/miniA_04_mesh_attributes.npz")
    lab=attr["label_id"].astype(np.uint8); evi=attr["evidence_type"].astype(np.uint8)
    conf=attr["confidence"].astype(np.float32); views=attr["visible_view_count"].astype(np.float32)
    classes=[str(x) for x in attr["classes"]]
    V,F=lean_obj(f"{OUT}/terra/MINIA/MINIA.obj")
    assert len(F)==len(lab), (len(F),len(lab))
    area=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)/2
    tot_a=float(area.sum()); N=len(F)
    rows=[]
    for cid in range(0,len(classes)+1):
        m=(lab==cid)
        if cid==0:
            name="unknown"
        else:
            name=classes[cid-1]
        faces=int(m.sum()); a=float(area[m].sum()); obs=int((m&(evi==1)).sum()); inf=int((m&(evi==2)).sum())
        mc=float(conf[m].mean()) if m.any() else 0.0; mv=float(views[m].mean()) if m.any() else 0.0
        rows.append({"class":name,"faces":faces,"face_ratio":round(faces/max(N,1),6),
                     "area_m2":round(a,2),"area_ratio":round(a/max(tot_a,1e-9),6),
                     "observed_faces":obs,"inferred_faces":inf,
                     "mean_conf":round(mc,4),"mean_views":round(mv,2)})
    with open(f"{OUT}/miniA_04_class_stats.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump({"faces":N,"area_m2":round(tot_a,2),"classes":rows},open(f"{OUT}/miniA_04_class_stats.json","w"),ensure_ascii=False,indent=2)
    print("MINIA_STATS",json.dumps({r["class"]:r["faces"] for r in rows if r["faces"]>0},ensure_ascii=False))

if __name__=="__main__": main()
