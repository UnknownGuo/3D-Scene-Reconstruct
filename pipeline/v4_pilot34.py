#!/usr/bin/env python3
"""v4 fixed 30 FPS + 4 independent regression frames.

- frozen 30-frame list and v4 vocab SHA; no window_exp; no threshold changes.
- outputs only under stage1_sem/pilot_v4/; flat pilot_30/ read-only.
- 30-frame mean excludes the 4 regression frames.
"""
import csv, json, os, sys, time, hashlib
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config
from adapters.grounding_sam2 import GroundingSam2Adapter
from hierarchy_v4 import load_v4, run_parent_layer, run_part_layer, frame_stats
import render_layers
from v4_smoke import load_rgb, diag_roi, side_by_side

REPO=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S="/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
V=os.path.join(S,"pilot_v4"); FLAT=os.path.join(S,"pilot_30","seg")
V4=os.path.join(REPO,"configs","01_scene_vocab_v4.json")
FROZEN=os.path.join(REPO,"docs","pilot30_frozen")


def rows():
    fps=list(csv.DictReader(open(os.path.join(FROZEN,"pilot_30_frames.csv"),encoding="utf-8")))
    cmp=list(csv.DictReader(open(os.path.join(FROZEN,"pilot_compare_frames.csv"),encoding="utf-8")))
    out=[]
    for r in fps: out.append({**r,"source":"fps30"})
    for r in cmp: out.append({**r,"source":"compare"})
    return out


def manifest():
    return {r["global_index"]:r for r in csv.DictReader(open(os.path.join(S,"photo_split_manifest.csv"),encoding="utf-8"))}


def label_metrics(lm, classes):
    bc=np.bincount(lm.ravel(),minlength=21); n=lm.size
    return {"BG":round(float(bc[0]/n*100),3),
            "building_facade_concrete":round(float(bc[1]/n*100),3),
            "building_facade_glass":round(float(bc[2]/n*100),3),
            "balcony_railing_metal":round(float(bc[3]/n*100),3),
            "asphalt_road":round(float(bc[4]/n*100),3),
            "rooftop_structures":round(float(bc[5]/n*100),3),
            "sidewalk_pavement":round(float(bc[6]/n*100),3),
            "grass_lawn":round(float(bc[9]/n*100),3),
            "bare_soil_land":round(float(bc[11]/n*100),3)}


def main():
    t0=time.time(); torch.cuda.reset_peak_memory_stats()
    cfg=load_config(); v,classes,parents,parts=load_v4(V4)
    assert hashlib.sha256(open(V4,"rb").read()).hexdigest()=="a6d446de75584d624f455893fd22a4520dddf73b6427935d5c0eb15ca8e4469a"
    os.makedirs(os.path.join(V,"seg","A"),exist_ok=True); os.makedirs(os.path.join(V,"seg","B"),exist_ok=True)
    os.makedirs(os.path.join(V,"render"),exist_ok=True); os.makedirs(os.path.join(V,"compare"),exist_ok=True)
    adapter=GroundingSam2Adapter(cfg); man=manifest(); diag=json.load(open(os.path.join(V,"v4_local_diagnostics.json"),encoding="utf-8"))
    rows_in=rows(); summary=[]; tracks={}; checks_bg=[]; render_checks=[]; boundary_rows=[]
    for k,r in enumerate(rows_in):
        gi=r["global_index"]; reg=r["region"]; src=r["source"]
        m=man[gi]; path=os.path.join(cfg["project"]["photo_root"],m["flight"],m["filename"])
        img2048,_=load_rgb(path,2048); bgr8=cv2.imread(path); img8k=cv2.cvtColor(bgr8,cv2.COLOR_BGR2RGB)
        pm=run_parent_layer(img2048,adapter,parents,cfg["gate3"]["segment"],model_size=1024,image8k=img8k,recheck_budget=1)
        qm=run_part_layer(img8k,pm,adapter,parts,cfg["gate3"]["segment"],model_size=1024)
        st=frame_stats(pm,qm,parents,parts,area_status="unknown")
        segdir=os.path.join(V,"seg",reg); npz=os.path.join(segdir,f"seg_{gi}.npz")
        np.savez_compressed(npz,parent_class_map=pm["parent_class_map"],parent_instance_map=pm["parent_instance_map"],
            parent_conf_map=pm["parent_conf_map"],part_class_map=qm["part_class_map"],part_conf_map=qm["part_conf_map"],
            part_parent_instance_map=qm["part_parent_instance_map"],label_map=qm["label_map"],label_conf_map=qm["label_conf_map"],
            parent_instance_meta=np.array(json.dumps(pm["instance_meta"],ensure_ascii=False)))
        meta={"region":reg,"global_index":int(gi),"source":src,"stats":st,
              "parent_instance_meta":pm["instance_meta"],"parent_rejected":pm["rejected"],
              "part_outside":qm["outside"],"part_crops":qm["crops"],
              "boundary_rechecks":qm.get("boundary_rechecks",[]),
              "backend_input_wh":next((c.get("backend_input_wh") for c in qm["crops"] if c.get("backend_input_wh")),None)}
        json.dump(meta,open(os.path.join(segdir,f"seg_{gi}_meta.json"),"w"),ensure_ascii=False,indent=2)
        render_layers.render(npz,img2048,os.path.join(V,"render"),f"{reg}_{gi}")
        # BG equality
        z=np.load(npz); pb=(z["parent_class_map"]==0); lb=(z["label_map"]==0)
        checks_bg.append({"region":reg,"global_index":int(gi),"source":src,"parent_bg":int(pb.sum()),"label_bg":int(lb.sum()),"equal":bool(np.array_equal(pb,lb)),"pixels":int(lb.size)})
        assert np.array_equal(pb,lb), (gi,"BG mismatch")
        # CSV vs NPZ counts (renderer already asserts; re-check CSV here)
        rows_counts=list(csv.DictReader(open(os.path.join(V,"render",f"{reg}_{gi}_counts.csv"))))
        got={}
        for x in rows_counts: got.setdefault(x["layer"],{})[x["class"]]=int(x["pixels"])
        for layer,arr in (("parent",z["parent_class_map"]),("part",z["part_class_map"]),("label",z["label_map"])):
            bc=np.bincount(arr.ravel(),minlength=21)
            exp={render_layers.NAMES[i]:int(bc[i]) for i in range(1,21) if bc[i]>0}
            assert got.get(layer,{})==exp,(gi,layer)
        render_checks.append({"region":reg,"global_index":int(gi),"ok":True})
        rec={**st,"region":reg,"global_index":int(gi),"source":src,
             "boundary_dropped":st["boundary_dropped"],"boundary_recheck_crops":st["boundary_recheck_crops"]}
        summary.append(rec); boundary_rows.append(rec)
        tracks[gi]=qm["crops"]
        if gi in diag["frames"]:
            diag["frames"][gi].update({"status":"run","result":diag_roi(diag["frames"][gi]["roi_norm"],pm,qm,pm["candidates"],qm["candidates"])})
        if src=="compare":
            old=os.path.join(S,"pilot_30","seg",reg,f"seg_{gi}_overlay.jpg")
            for layer in ("parent","part","label"):
                new=os.path.join(V,"render",f"{reg}_{gi}_{layer}.jpg")
                if os.path.exists(old) and os.path.exists(new):
                    side_by_side(old,new,os.path.join(V,"compare",f"compare_{gi}_{layer}.jpg"),f"OLDFLAT v3.0 g{gi} {reg}",f"NEW v4 {layer} g{gi} {reg}")
        print(f"[{k+1}/{len(rows_in)}] {reg} g{gi} {src} BG={st['parent_BG_ratio']} part={st['part_ratio_full']} drop={st['boundary_dropped']} peak={round(torch.cuda.max_memory_allocated()/1024**2,1)}MiB",flush=True)
    # summaries
    def avg(rr, keys):
        return {k:round(float(np.mean([x[k] for x in rr])),4) for k in keys}
    cols=["region","global_index","source","parent_BG_ratio","part_ratio_full","part_ratio_of_parent","unknown_pixels",
          "area_prior_warnings","actual_rejects","failure_reason","total_instances","part_parent_instances","part_candidates",
          "part_outside_pixels","raw_parent_candidates","deduped_parent_candidates","valid_parent_instances",
          "tiny_parent_instances","crop_parent_instances","total_crops","skipped_tiny","elongated_instances",
          "boundary_dropped","boundary_recheck_crops","recheck_raw","recheck_after_dedup","recheck_won_pixels",
          "fullscreen_parent_candidates"]
    fps=[x for x in summary if x["source"]=="fps30"]; cmp=[x for x in summary if x["source"]=="compare"]
    num_cols=[c for c in cols[3:] if c!="failure_reason"]
    with open(os.path.join(V,"pilot_v4_30_summary.csv"),"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore"); w.writeheader(); w.writerows(fps)
        av={"region":"A+B","global_index":"AVERAGE","source":"fps30","failure_reason":"-"}
        for c in num_cols: av[c]=round(float(np.mean([x[c] for x in fps])),4)
        w.writerow(av)
    with open(os.path.join(V,"pilot_v4_4_regression_summary.csv"),"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore"); w.writeheader(); w.writerows(cmp)
    # same-caliber label vs flat
    same=[]; red={}
    for src_rows,scope in ((fps,"fps30"),(cmp,"compare")):
        for direction,pathbase in (("flat_v3",FLAT),("v4_label",os.path.join(V,"seg"))):
            for r in src_rows:
                p=os.path.join(pathbase,r["region"],f"seg_{r['global_index']}.npz")
                lm=np.load(p)["label_map"]; met=label_metrics(lm,classes)
                same.append({"scope":scope,"frame":r["global_index"],"region":r["region"],"source":direction,**met})
    # averages for 30 flat/v4
    for direction in ("flat_v3","v4_label"):
        rr=[x for x in same if x["scope"]=="fps30" and x["source"]==direction]
        if rr:
            met={"scope":"fps30_mean","frame":"AVERAGE","region":"A+B","source":direction}
            for c in ["BG","building_facade_concrete","building_facade_glass","balcony_railing_metal","asphalt_road","rooftop_structures","sidewalk_pavement","grass_lawn","bare_soil_land"]:
                met[c]=round(float(np.mean([x[c] for x in rr])),3)
            same.append(met)
    with open(os.path.join(V,"v4_vs_flat_label_same_caliber_30avg_4frames.csv"),"w",newline="",encoding="utf-8") as f:
        cols2=["scope","frame","region","source","BG","building_facade_concrete","building_facade_glass","balcony_railing_metal","asphalt_road","rooftop_structures","sidewalk_pavement","grass_lawn","bare_soil_land"]
        w=csv.DictWriter(f,fieldnames=cols2,extrasaction="ignore"); w.writeheader(); w.writerows(same)
    # redlines from frozen manifest
    man_err=json.load(open(os.path.join(FROZEN,"error_manifest.json"),encoding="utf-8"))["pre_registered"]
    for r in cmp:
        met=[x for x in same if x["scope"]=="compare" and x["frame"]==r["global_index"] and x["source"]=="v4_label"][0]
        rules=man_err[str(r["global_index"])]["red_line"]; reasons=[]
        def chk(key,op,label):
            val=met[label]/100.0; good=(val>=key) if op==">=" else (val<=key)
            reasons.append({"metric":label,"value":round(val,6),"op":op,"threshold":key,"pass":bool(good)})
        if "concrete_min" in rules: chk(rules["concrete_min"],">=","building_facade_concrete")
        if "glass_max" in rules: chk(rules["glass_max"],"<=","building_facade_glass")
        if "rooftop_max" in rules: chk(rules["rooftop_max"],"<=","rooftop_structures")
        if "BG_max" in rules: chk(rules["BG_max"],"<=","BG")
        red[r["global_index"]]={"status":"PASS" if all(x["pass"] for x in reasons) else "FAIL","metrics":met,"rules":reasons}
    json.dump({"redlines":red,"all_pass":all(v["status"]=="PASS" for v in red.values())},open(os.path.join(V,"redline_status.json"),"w"),ensure_ascii=False,indent=2)
    json.dump({"checks_bg":checks_bg,"render_checks":render_checks,
               "all_bg_equal":all(x["equal"] for x in checks_bg),"all_render_ok":all(x["ok"] for x in render_checks)},
              open(os.path.join(V,"v4_34_checks.json"),"w"),ensure_ascii=False,indent=2)
    json.dump(tracks,open(os.path.join(V,"part_crop_tracking_34.json"),"w"),ensure_ascii=False,indent=2)
    json.dump(diag,open(os.path.join(V,"v4_local_diagnostics.json"),"w"),ensure_ascii=False,indent=2)
    json.dump({"frames":len(rows_in),"fps30":len(fps),"compare":len(cmp),
               "gpu_peak_mib":round(torch.cuda.max_memory_allocated()/1024**2,1),
               "elapsed_sec":round(time.time()-t0,1),
               "vocab_path":V4,"vocab_sha256":hashlib.sha256(open(V4,"rb").read()).hexdigest(),
               "output_dir":V,"flat_baseline_read_only":os.path.join(S,"pilot_30")},
              open(os.path.join(V,"v4_34_run_meta.json"),"w"),ensure_ascii=False,indent=2)
    print("V4_34_DONE",json.dumps({"redlines":red,"gpu_peak_mib":round(torch.cuda.max_memory_allocated()/1024**2,1),"elapsed":round(time.time()-t0,1)},ensure_ascii=False))


if __name__=="__main__":
    main()
