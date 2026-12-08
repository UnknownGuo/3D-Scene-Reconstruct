#!/usr/bin/env python3
"""Budgeted expanded-ROI replay for one L2 crop, no production logic change."""
import csv, hashlib, json, os, sys
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config
from transforms import RoiTransform
from hierarchy_v4 import load_v4
from v4_trace_replay import bbox_pixels


def main():
    cfg = json.load(open(sys.argv[1], encoding="utf-8")); out = cfg["output_dir"]; os.makedirs(out, exist_ok=True)
    sha = hashlib.sha256(open(cfg["vocab_path"], "rb").read()).hexdigest()
    assert sha == cfg["vocab_sha256"], (sha, cfg["vocab_sha256"])
    v, classes, parents, parts = load_v4(cfg["vocab_path"])
    z = np.load(cfg["npz_path"]); pcls=z["parent_class_map"]; pinst=z["parent_instance_map"]; q=z["part_class_map"]; lab=z["label_map"]
    pid=int(cfg["parent_instance_id"]); pm=pinst==pid; pcid=int(np.bincount(pcls[pm]).argmax())
    part_ids=sorted([cid for cid,c in parts.items() if int(c["parent_class_id"])==pcid])
    th={cid:float(parts[cid]["threshold"]) for cid in part_ids}
    man={r["global_index"]:r for r in csv.DictReader(open(cfg["manifest"], encoding="utf-8"))}; r=man[cfg["global_index"]]
    img=cv2.imread(os.path.join(cfg["photo_root"], r["flight"], r["filename"])); H8,W8=img.shape[:2]
    Hp,Wp=pcls.shape
    # original trace candidate for same segment/class 5
    ot=json.load(open(os.path.join(cfg["original_trace_dir"],"trace_candidates.json")))
    orig=[c for c in ot["candidates"] if c["segment_index"]==int(cfg["segment_index"]) and c["class_id"]==5]
    assert len(orig)==1, len(orig)
    old=orig[0]
    oldmask=np.load(os.path.join(cfg["original_trace_dir"],"trace_masks.npz"))[old["candidate_id"]+"_clipped2048"]
    # run expanded ROI
    g=load_config(); dtype=cfg.get("dtype",g["gate3"]["segment"]["dtype"]); autocast=dtype=="fp16"
    proc=AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base", local_files_only=True)
    gd=AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base", local_files_only=True).to("cuda").eval()
    sam=SAM2ImagePredictor(build_sam2(g["project"]["sam2_cfg"], g["project"]["sam2_cfg"] if False else g["project"]["sam2_ckpt"], device="cuda"))
    roi_new=[int(v) for v in cfg["expanded_roi8k"]]
    tf=RoiTransform.from_roi(W8,H8,roi_new,int(cfg["model_size"]),pad=False)
    model=tf.to_model_image(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)); Hm,Wm=model.shape[:2]
    prompts=[" . ".join(parts[cid]["phrases"])+" ." for cid in part_ids]
    inputs=proc(images=[Image.fromarray(model)]*len(part_ids),text=prompts,return_tensors="pt",padding=True,truncation=True).to("cuda")
    if autocast:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): mo=gd(**inputs)
    else:
        with torch.no_grad(): mo=gd(**inputs)
    res=proc.post_process_grounded_object_detection(mo,input_ids=inputs.input_ids,threshold=min(th.values()),text_threshold=float(cfg.get("txt_threshold",0.25)),target_sizes=[(Hm,Wm)]*len(part_ids))
    backend_wh=[int(inputs["pixel_values"].shape[-2]),int(inputs["pixel_values"].shape[-1])]
    sam.set_image(model)
    cands=[]
    for cid,rr in zip(part_ids,res):
        tl=rr.get("text_labels",[])
        for bi,(b,sc) in enumerate(zip(rr["boxes"].tolist(),rr["scores"].tolist())):
            if sc<th[cid]: continue
            mk,_,_=sam.predict(box=np.asarray(b,np.float32),multimask_output=False); raw=mk[0]>0
            full=tf.mask_to_orig(raw,(H8,W8)); m2048=cv2.resize(full.astype(np.uint8),(Wp,Hp),interpolation=cv2.INTER_NEAREST)>0
            clipped=m2048&pm; outside=int((m2048&~pm).sum())
            cands.append({"candidate_id":f"expanded_p{pid}_seg{cfg['segment_index']}_c{cid}_b{bi}","class_id":cid,"class_label":parts[cid]["label"],
                          "matched_text":tl[bi] if bi<len(tl) else "","score":float(sc),"raw_box_model_xyxy":[float(x) for x in b],
                          "model_wh":[Hm,Wm],"backend_input_wh":backend_wh,"roi8k":roi_new,"transform":tf.meta(),
                          "stages":{"gdinobox":bbox_pixels(raw)&{} if False else {"coord":"model_input_xyxy","bbox":[float(x) for x in b],"pixels":None,"score":float(sc),"matched_text":tl[bi] if bi<len(tl) else ""},
                                    "sam2_raw_mask_model":{"coord":"model_input_mask",**bbox_pixels(raw),"shape":list(raw.shape)},
                                    "mask2048":{"coord":"2048 map",**bbox_pixels(m2048),"shape":list(m2048.shape)},
                                    "parent_clipped":{"coord":"2048 map",**bbox_pixels(clipped),"shape":list(clipped.shape),"outside_pixels":outside}},
                          "mask_model":raw,"mask_full8k":full,"mask2048":m2048,"clipped2048":clipped,"outside_pixels":outside})
    # compare old/new on same full grid, original ROI and original roof mask
    old_roof=oldmask
    new_roof=np.zeros((Hp,Wp),bool)
    new_roof_preclip=np.zeros((Hp,Wp),bool)
    for c in cands:
        if c["class_id"]==5:
            new_roof |= c["clipped2048"]
            new_roof_preclip |= c["mask2048"]
    roi_old=[int(v)//4 for v in cfg["original_roi8k"]]  # 8K -> 2048 (0,712,300,1365)
    roi_mask=np.zeros((Hp,Wp),bool); roi_mask[roi_old[1]:roi_old[3],roi_old[0]:roi_old[2]]=True
    inter=old_roof&new_roof; union=old_roof|new_roof
    comp={"old_roof_pixels":int(old_roof.sum()),"new_roof_pixels":int(new_roof.sum()),
          "intersection":int(inter.sum()),"union":int(union.sum()),
          "old_covered_by_new_ratio":round(float(inter.sum()/max(old_roof.sum(),1)),4),
          "new_inside_old_roof_ratio":round(float(inter.sum()/max(new_roof.sum(),1)),4),
          "new_roof_preclip_pixels":int(new_roof_preclip.sum()),
          "new_roof_inside_original_roi":int((new_roof&roi_mask).sum()),
          "new_roof_outside_original_roi":int((new_roof&~roi_mask).sum()),
          "old_roof_bbox":bbox_pixels(old_roof),"new_roof_bbox":bbox_pixels(new_roof),
          "old_roi_2048":roi_old,"original_roi8k":cfg["original_roi8k"],"expanded_roi8k":roi_new}
    # save
    keys={}
    for c in cands:
        for k in ["mask_model","mask_full8k","mask2048","clipped2048"]: keys[c["candidate_id"]+"_"+k]=c[k]
    np.savez_compressed(os.path.join(out,"expanded_masks.npz"),**keys)
    for c in cands:
        for k in ["mask_model","mask_full8k","mask2048","clipped2048"]: c.pop(k,None)
    meta={"config":cfg,"old_candidate":old,"expanded_candidates":cands,"comparison":comp}
    json.dump(meta,open(os.path.join(out,"expanded_candidates.json"),"w"),ensure_ascii=False,indent=2)
    rows=[]
    for c in cands:
        for s,vv in c["stages"].items():
            rows.append({"candidate_id":c["candidate_id"],"stage":s,"coord":vv.get("coord",""),"bbox":json.dumps(vv.get("bbox")),"pixels":vv.get("pixels"),"score":c["score"],"matched_text":c["matched_text"]})
    with open(os.path.join(out,"expanded_stage_metrics.csv"),"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["candidate_id","stage","coord","bbox","pixels","score","matched_text"]); w.writeheader(); w.writerows(rows)
    # visual: original crop old mask vs expanded crop new mask, same full-grid overlay
    x0,y0,x1,y1=roi_new; crop=img[y0:y1,x0:x1].copy()
    newfull=np.zeros((H8,W8),bool)
    for c in cands:
        # recompute from saved mask? use c mask before pop impossible; load npz
        pass
    zm=np.load(os.path.join(out,"expanded_masks.npz"))
    for c in meta["expanded_candidates"]:
        newfull |= zm[c["candidate_id"]+"_mask_full8k"]
    vis=crop.copy(); mc=newfull[y0:y1,x0:x1]; vis[mc]=(0.35*np.array([40,40,255])+0.65*vis[mc]).astype(np.uint8)
    cv2.putText(vis,"EXPANDED ROI; original-old roof coverage %.2f%%"%(comp["old_covered_by_new_ratio"]*100),(8,28),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    cv2.imwrite(os.path.join(out,"expanded_overlay.jpg"),vis,[cv2.IMWRITE_JPEG_QUALITY,90])
    print("EXPAND_DONE",json.dumps({"comparison":comp,"candidates":[{k:c[k] for k in ["candidate_id","class_label","matched_text","score","model_wh","backend_input_wh"]} for c in meta["expanded_candidates"]]},ensure_ascii=False))

if __name__=="__main__":
    main()
