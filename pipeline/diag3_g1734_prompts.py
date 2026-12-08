#!/usr/bin/env python3
"""g1734 same-crop prompt-organization diagnostic, no production mapping."""
import json, os, sys, time
import cv2, numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config
from adapters.grounding_sam2 import GroundingSam2Adapter
from hierarchy_v4 import load_v4
from diag2_trace import TracingBackend, bbox

S="/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
V=os.path.join(S,"pilot_v4"); OUT=os.path.join(V,"diag3"); os.makedirs(OUT,exist_ok=True)
VOCAB=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"configs","01_scene_vocab_v4.json")
GI="1734"; REG="A"; PID=2
CROP=[4904,0,8192,5460]; ROI=[1300,0,2048,1365]
CTRL=[1750,0,1845,115]; CTRL8=[7000,0,7380,460]
TIGHT=[6800,0,7580,700]


def main():
    t0=time.time(); torch.cuda.reset_peak_memory_stats()
    cfg=load_config(); _,_,_,parts=load_v4(VOCAB)
    adapter=GroundingSam2Adapter(cfg, backend=TracingBackend(cfg))
    import csv
    man={r["global_index"]:r for r in csv.DictReader(open(f"{S}/photo_split_manifest.csv",encoding="utf-8"))}
    m=man[GI]; p=os.path.join(cfg["project"]["photo_root"],m["flight"],m["filename"])
    im8=cv2.cvtColor(cv2.imread(p),cv2.COLOR_BGR2RGB)
    z=np.load(os.path.join(V,"seg",REG,f"seg_{GI}.npz"))
    pcm=z["parent_class_map"]; pim=z["parent_instance_map"]
    pm=pim==PID
    Hp,Wp=pcm.shape
    ctrl=np.zeros((Hp,Wp),bool); ctrl[CTRL[1]:CTRL[3],CTRL[0]:CTRL[2]]=True
    thresholds={cid:float(parts[cid]["threshold"]) for cid in (2,3,5)}
    texts={cid:adapter.join_phrases(parts[cid]["phrases"]) for cid in (2,3,5)}
    variants={}
    # A original; B single full roof phrase; C roof token only; D solar panel token only
    variants["A_original"]={2:parts[2]["phrases"],3:parts[3]["phrases"],5:parts[5]["phrases"]}
    variants["B_single_phrase"]={2:parts[2]["phrases"],3:parts[3]["phrases"],5:["roof solar panel"]}
    variants["C_roof_only"]={2:parts[2]["phrases"],3:parts[3]["phrases"],5:["roof"]}
    variants["D_solar_only"]={2:parts[2]["phrases"],3:parts[3]["phrases"],5:["solar panel"]}
    out={"frame":GI,"parent_instance_id":PID,"crop_roi8k":CROP,"roi_2048":ROI,
         "control_bbox_2048":CTRL,"control_bbox_8k":CTRL8,"tight_crop_8k":TIGHT,
         "variants":{}}
    for name,classes in variants.items():
        recs=adapter.detect_and_segment_roi(im8,CROP,classes,thresholds,1024)
        dets=getattr(adapter.backend,"last_dets",[])
        cands=[]
        for i,r in enumerate(recs):
            m8=r["mask"]; cm=m8[CROP[1]:CROP[3],CROP[0]:CROP[2]]
            m2048=cv2.resize(m8.astype(np.uint8),(Wp,Hp),interpolation=cv2.INTER_NEAREST)>0
            inside=m2048&pm; outside=int((m2048&(~pm)).sum())
            ov=int((inside&ctrl).sum())
            cid=int(r["class_id"])
            cands.append({
                "class_id":cid,"class_label":parts[cid]["label"],
                "prompt_text":adapter.join_phrases(classes[cid]),
                "matched_text":dets[i]["matched_text"] if i<len(dets) else "",
                "score":round(float(r["score"]),6),
                "box_model":[round(float(v),2) for v in r["box_model"]],
                "box_8k":[round(float(v),2) for v in r["box"]],
                "model_wh":r["model_wh"],"backend_input_wh":r["backend_input_wh"],
                "model_box_frac":[round(float(r["box_model"][2]-r["box_model"][0])/max(r["model_wh"][0],1),4),
                                  round(float(r["box_model"][3]-r["box_model"][1])/max(r["model_wh"][1],1),4)],
                "raw_mask_px_8k":int(m8.sum()),
                "mask_crop_frac":round(float(cm.sum())/max(cm.size,1),6),
                "inside_parent_px":int(inside.sum()),
                "outside_parent_px":outside,
                "parent_coverage":round(float(inside.sum())/max(int(pm.sum()),1),6),
                "inside_bbox_2048":bbox(inside),
                "control_overlap_px":ov,
                "control_coverage_of_candidate":round(float(ov)/max(int(inside.sum()),1),6),
                "candidate_coverage_of_control":round(float(ov)/max(int(ctrl.sum()),1),6),
            })
        out["variants"][name]={"classes":{str(k):v for k,v in classes.items()},
                                "texts":{str(k):adapter.join_phrases(v) for k,v in classes.items()},
                                "candidates":cands}
        # save masks for roof candidates at 2048
        roof=[c for c in cands if c["class_id"]==5]
        if roof:
            idx=max(range(len(cands)),key=lambda j:(cands[j]["class_id"]==5,cands[j]["inside_parent_px"]))
            m2048=cv2.resize(recs[idx]["mask"].astype(np.uint8),(Wp,Hp),interpolation=cv2.INTER_NEAREST)>0
            np.savez_compressed(os.path.join(OUT,f"g1734_{name}_roof_masks.npz"),
                                raw2048=m2048,clipped2048=(m2048&pm),control=ctrl)
        print("VARIANT",name,json.dumps([{k:c[k] for k in ("class_id","matched_text","score","model_box_frac","raw_mask_px_8k","inside_parent_px","parent_coverage","control_overlap_px")} for c in cands],ensure_ascii=False),flush=True)
    # tight crop around the real solar water heater array
    classes={5:parts[5]["phrases"]}; th={5:thresholds[5]}
    recs=adapter.detect_and_segment_roi(im8,TIGHT,classes,th,1024)
    dets=getattr(adapter.backend,"last_dets",[])
    tc=[]
    for i,r in enumerate(recs):
        m8=r["mask"]; cm=m8[TIGHT[1]:TIGHT[3],TIGHT[0]:TIGHT[2]]
        m2048=cv2.resize(m8.astype(np.uint8),(Wp,Hp),interpolation=cv2.INTER_NEAREST)>0
        inside=m2048&pm; ov=int((inside&ctrl).sum())
        tc.append({"class_id":int(r["class_id"]),"class_label":parts[5]["label"],
                   "prompt_text":adapter.join_phrases(classes[5]),
                   "matched_text":dets[i]["matched_text"] if i<len(dets) else "",
                   "score":round(float(r["score"]),6),
                   "box_model":[round(float(v),2) for v in r["box_model"]],
                   "box_8k":[round(float(v),2) for v in r["box"]],
                   "model_wh":r["model_wh"],"backend_input_wh":r["backend_input_wh"],
                   "model_box_frac":[round(float(r["box_model"][2]-r["box_model"][0])/max(r["model_wh"][0],1),4),
                                     round(float(r["box_model"][3]-r["box_model"][1])/max(r["model_wh"][1],1),4)],
                   "raw_mask_px_8k":int(m8.sum()),
                   "mask_crop_frac":round(float(cm.sum())/max(cm.size,1),6),
                   "inside_parent_px":int(inside.sum()),
                   "outside_parent_px":int((m2048&(~pm)).sum()),
                   "parent_coverage":round(float(inside.sum())/max(int(pm.sum()),1),6),
                   "inside_bbox_2048":bbox(inside),
                   "control_overlap_px":ov,
                   "control_coverage_of_candidate":round(float(ov)/max(int(inside.sum()),1),6),
                   "candidate_coverage_of_control":round(float(ov)/max(int(ctrl.sum()),1),6)})
    out["tight_crop"]={"classes":{str(5):classes[5]},"text":adapter.join_phrases(classes[5]),"candidates":tc}
    if tc:
        idx=max(range(len(tc)),key=lambda j:tc[j]["control_overlap_px"])
        m2048=cv2.resize(recs[idx]["mask"].astype(np.uint8),(Wp,Hp),interpolation=cv2.INTER_NEAREST)>0
        np.savez_compressed(os.path.join(OUT,"g1734_tight_control_masks.npz"),
                            raw2048=m2048,clipped2048=(m2048&pm),control=ctrl)
    out["gpu_peak_mib"]=round(torch.cuda.max_memory_allocated()/1024**2,1)
    out["elapsed_sec"]=round(time.time()-t0,1)
    out["note"]="same crop, prompt organization only; no production mapping; tight crop is manual diagnostic"
    json.dump(out,open(os.path.join(OUT,"g1734_prompt_variants.json"),"w"),ensure_ascii=False,indent=2)
    print("PROMPT_DONE",json.dumps({"gpu":out["gpu_peak_mib"],"sec":out["elapsed_sec"],
          "tight":[{"matched":c["matched_text"],"score":c["score"],"box":c["box_8k"],
                    "inside":c["inside_parent_px"],"ctrl_ov":c["control_overlap_px"],
                    "ctrl_frac":c["candidate_coverage_of_control"]} for c in tc]},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
