#!/usr/bin/env python3
"""Run patched L1 parent layer on the mini-A selected frames; no L2."""
import csv,json,os,sys,time
import cv2,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import load_config
from adapters.grounding_sam2 import GroundingSam2Adapter
from hierarchy_v4 import load_v4,run_parent_layer
from v4_smoke import load_rgb
S="/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
OUT=f"{S}/pilot_miniA_3d"; VOCAB=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"configs","01_scene_vocab_v4.json")
def main():
    t0=time.time(); torch.cuda.reset_peak_memory_stats(); os.makedirs(f"{OUT}/seg/miniA",exist_ok=True)
    cfg=load_config(); _,_,parents,_=load_v4(VOCAB); adapter=GroundingSam2Adapter(cfg)
    man={r["global_index"]:r for r in csv.DictReader(open(f"{S}/photo_split_manifest.csv",encoding="utf-8"))}
    rows=list(csv.DictReader(open(f"{OUT}/miniA_frames.csv",encoding="utf-8")))
    limit=int(os.environ.get("MINIA_LIMIT","0"))
    if limit>0: rows=rows[:limit]
    for k,r in enumerate(rows):
        gi=r["global_index"]; m=man[gi]
        p=os.path.join(cfg["project"]["photo_root"],m["flight"],m["filename"])
        img2048,_=load_rgb(p,2048); img8k=cv2.cvtColor(cv2.imread(p),cv2.COLOR_BGR2RGB)
        pm=run_parent_layer(img2048,adapter,parents,cfg["gate3"]["segment"],model_size=1024,image8k=img8k,recheck_budget=1)
        np.savez_compressed(f"{OUT}/seg/miniA/seg_{gi}.npz",
            label_map=pm["parent_class_map"],conf_map=pm["parent_conf_map"],
            parent_class_map=pm["parent_class_map"],parent_instance_map=pm["parent_instance_map"],
            parent_conf_map=pm["parent_conf_map"])
        meta={"global_index":int(gi),"filename":m["filename"],"rejected":pm["rejected"],
              "raw_count":pm["raw_count"],"deduped_count":pm["deduped_count"],
              "parent_BG_ratio":round(float((pm["parent_class_map"]==0).mean()),6),
              "parent_class_pixels":{str(c):int((pm["parent_class_map"]==c).sum()) for c in range(1,21) if (pm["parent_class_map"]==c).any()}}
        json.dump(meta,open(f"{OUT}/seg/miniA/seg_{gi}_meta.json","w"),ensure_ascii=False,indent=2)
        print(f"[{k+1}/{len(rows)}] g{gi} BG={meta['parent_BG_ratio']} raw={pm['raw_count']} dedup={pm['deduped_count']}",flush=True)
    meta={"frames":len(rows),"gpu_peak_mib":round(torch.cuda.max_memory_allocated()/1024**2,1),
          "elapsed_sec":round(time.time()-t0,1),"patch":"L1 full-image SAM2",
          "bbox":[172.3,-10.1,248.3,42.9]}
    json.dump(meta,open(f"{OUT}/l1_run_meta.json","w"),ensure_ascii=False,indent=2)
    print("MINIA_L1_DONE",json.dumps(meta,ensure_ascii=False))
if __name__=="__main__": main()
