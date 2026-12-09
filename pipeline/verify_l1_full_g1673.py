#!/usr/bin/env python3
"""Single-frame check: patched L1 full-image SAM2 on g1673."""
import json, os, sys, time
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config
from adapters.grounding_sam2 import GroundingSam2Adapter
from hierarchy_v4 import load_v4, run_parent_layer
from v4_smoke import load_rgb

S="/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
V=os.path.join(S,"pilot_v4"); OUT=os.path.join(V,"l1_fullpatch_g1673"); os.makedirs(OUT,exist_ok=True)
VOCAB=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"configs","01_scene_vocab_v4.json")
ROI=[1186,493,1956,1203]

def main():
    t0=time.time(); torch.cuda.reset_peak_memory_stats()
    cfg=load_config(); _,_,parents,_=load_v4(VOCAB)
    adapter=GroundingSam2Adapter(cfg)
    import csv
    man={r["global_index"]:r for r in csv.DictReader(open(f"{S}/photo_split_manifest.csv",encoding="utf-8"))}
    m=man["1673"]; p=os.path.join(cfg["project"]["photo_root"],m["flight"],m["filename"])
    img2048,_=load_rgb(p,2048); bgr8=cv2.imread(p); img8k=cv2.cvtColor(bgr8,cv2.COLOR_BGR2RGB)
    pm=run_parent_layer(img2048,adapter,parents,cfg["gate3"]["segment"],model_size=1024,image8k=img8k,recheck_budget=1)
    x0,y0,x1,y1=ROI
    bc=np.bincount(pm["parent_class_map"][y0:y1,x0:x1].ravel(),minlength=21)
    roi={"BG":int(bc[0]),"grass":int(bc[9]),"bare":int(bc[11]),"building":int(bc[1]),"pixels":int((x1-x0)*(y1-y0))}
    grass=[]
    for c in pm["candidates"]:
        if c["class_id"]==9:
            bb=c.get("box"); mk=c["mask"]
            ys,xs=np.where(mk)
            grass.append({"source":c.get("source"),"score":round(float(c["score"]),6),
                          "box":[round(float(v),2) for v in bb],
                          "mask_px":int(mk.sum()),
                          "roi_mask_px":int(mk[y0:y1,x0:x1].sum()),
                          "bbox":[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1] if len(xs) else None})
    grass.sort(key=lambda x:-x["mask_px"])
    flat=np.load(os.path.join(V,"diag3","flat_g1673_label2048.npz"))["label_map"]
    flat_grass=int((flat[y0:y1,x0:x1]==9).sum())
    old=np.load(os.path.join(V,"seg","A","seg_1673.npz"))["label_map"]
    old_grass=int((old[y0:y1,x0:x1]==9).sum())
    out={"roi":ROI,"roi_counts":roi,"flat_roi_grass":flat_grass,"old_v4_roi_grass":old_grass,
         "raw_count":pm["raw_count"],"deduped_count":pm["deduped_count"],
         "rejected":pm["rejected"],"grass_candidates":grass,
         "gpu_peak_mib":round(torch.cuda.max_memory_allocated()/1024**2,1),
         "elapsed_sec":round(time.time()-t0,1),
         "note":"patched L1: full+tile GDINO -> dedup in 2048 -> one full-image SAM2"}
    np.savez_compressed(os.path.join(OUT,"g1673_l1full.npz"),
        parent_class_map=pm["parent_class_map"],parent_instance_map=pm["parent_instance_map"],
        parent_conf_map=pm["parent_conf_map"])
    json.dump(out,open(os.path.join(OUT,"g1673_l1full.json"),"w"),ensure_ascii=False,indent=2)
    print("L1FULL_G1673",json.dumps(out,ensure_ascii=False))

if __name__=="__main__": main()
