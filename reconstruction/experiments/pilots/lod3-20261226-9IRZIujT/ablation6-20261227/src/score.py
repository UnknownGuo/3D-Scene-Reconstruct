"""Common frozen visual reference and independent mesh/readback checks."""
from collections import Counter
from pathlib import Path
import csv
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import shapely as sh

from inputs import CASE_KEYS, ROOT, V4, cameras, read, render, save, sha
from geometry import Host, OPEN, ROOF, Recheck, house_render, projection_box, outline
from pipeline import iou

ARMS=("G0","G1","G2","G3")

def seat_check(o,h):
    pts=np.asarray(o.get("contacts",[]))
    if not len(pts) or o["kind"] not in ROOF:
        return None
    support=[h.roof(p[:2]) for p in pts[:,0]]
    valid=[s is not None for s in support]
    check=dict(missing=int(len(valid)-sum(valid)),feet=len(valid))
    check["max_gap_m"]=float(max([abs(p[2]-s[0]) for p,s in zip(pts[:,0],support) if s is not None],default=0))
    clearance=Recheck.parts_clearance(o["parts"],h)
    check["body_min_m"]=float(clearance) if np.isfinite(clearance) else None
    check["clear"]=(check["missing"]==0 and check["max_gap_m"]<=.045
        and check["body_min_m"] is not None and check["body_min_m"]>=-.055
        and float(np.min(pts[:,1,2]-pts[:,0,2]))>0)
    return check

def scope_predictions(cam,host,objects,ids,reference):
    wall=reference["kind"]=="wall"
    height,width=cam["rgb"].shape[:2]
    polygon=sh.Polygon(reference["roi"])
    stretch=np.array([reference["shape"][0]/width,reference["shape"][1]/height])
    out=[]
    for i,o in enumerate(objects):
        kind=o["kind"]
        if (wall and kind not in OPEN) or (not wall and kind not in ROOF):
            continue
        kind="window" if kind in OPEN and kind!="door" else kind
        support=ids==i
        if int(support.sum())<8:
            continue
        xy=projection_box(cam,outline(o))
        if xy is None:
            continue
        a,b=(xy.reshape(2,2)*stretch).reshape(2,2)
        points=np.r_[a,b]
        if not polygon.covers(sh.Point(.5*(a+b))):
            continue
        out.append(dict(id=o["id"],kind=kind,box=points,cut=o.get("cut",False),part_count=len(o["parts"]),
                        rendered_pixels=int(support.sum()), object_index=i))
    return out

def evaluate(ref, pred, roof):
    matches=[]
    if ref and pred:
        matrix=np.array([[iou(np.asarray(r[1:]),np.asarray(p["box"])) for p in pred] for r in ref])
        kind=np.array([[r[0]==p["kind"] for p in pred] for r in ref])
        threshold=.20 if roof else .27
        good=(matrix>=threshold)&kind
        ii,jj=linear_sum_assignment(-(good.astype(float)*10+matrix*good))
        matches=[dict(ref=int(i),pred=int(j),iou=float(matrix[i,j]),strict=bool(matrix[i,j]>=.50)) for i,j in zip(ii,jj) if good[i,j]]
        remaining_ref=[i for i in range(len(ref)) if all(m["ref"]!=i for m in matches)]
        remaining_pred=[j for j in range(len(pred)) if all(m["pred"]!=j for m in matches)]
        confusions=[dict(ref=i,pred=j,iou=float(matrix[i,j]))
                    for i in remaining_ref for j in remaining_pred if matrix[i,j]>=threshold and not kind[i,j]]
    else:
        confusions=[]
    tp=len(matches)
    return dict(truth=len(ref),predicted=len(pred),tp=tp,fp=len(pred)-tp,fn=len(ref)-tp,
                strict_tp=sum(x["strict"] for x in matches),matches=matches,confusions=confusions,
                verified_cut_matches=sum(pred[m["pred"]]["cut"] for m in matches))

def guard_geometry(key,arm,hostmesh,h,result):
    variant_new=arm!="G0"
    protected=None
    if variant_new:
        old=h.data["f"]
        removed=np.asarray(hostmesh["removed_faces"],dtype=int)
        others=np.ones(len(old),bool)
        others[removed]=False
        protected=bool(np.array_equal(hostmesh["xyz"][:len(h.xyz)],h.xyz)
                       and np.array_equal(hostmesh["f"][:others.sum()],old[others])
                       and not np.intersect1d(removed,h.roof_ids).size)
    return protected

def image(key,arm,region,cam,overlay,ref,pred,res,folder):
    w,h=region["shape"]
    img=cv2.resize(cam["rgb"],(w,h))
    if overlay.shape[:2]!=img.shape[:2]:
        overlay=cv2.resize(overlay.astype("f4"),(w,h),interpolation=cv2.INTER_NEAREST).astype("i")
    render_image=img.copy()
    match={m["pred"] for m in res["matches"]}
    cv2.polylines(img,[np.asarray(region["roi"],dtype="i")],True,(255,215,65),2,cv2.LINE_AA)
    for i,r in enumerate(ref):
        a,b,c,d=map(int,r[1:])
        cv2.rectangle(img,(a,b),(c,d),(54,220,255),2)
        cv2.putText(img,str(i+1),(a,b-3),cv2.FONT_HERSHEY_PLAIN,1,(54,220,255),1)
    for i,q in enumerate(pred):
        a,b,c,d=map(int,q["box"])
        color=(65,215,65) if i in match else (52,74,247)
        mask=overlay==q["object_index"]
        render_image[mask]=.60*render_image[mask]+.40*np.asarray(color)
        cv2.rectangle(render_image,(a,b),(c,d),color,2)
        cv2.putText(render_image,q["id"],(a,b-3),cv2.FONT_HERSHEY_PLAIN,.85,color,1)
    cv2.polylines(render_image,[np.asarray(region["roi"],dtype="i")],True,(255,215,65),2)
    # Readable crop around the precise scoring region.
    roi=np.asarray(region["roi"])
    lo=np.maximum(roi.min(0)-35,0)
    hi=np.minimum(roi.max(0)+35,[w,h])
    a,b=lo
    c,d=hi
    canvas=np.hstack([img[b:d,a:c],render_image[b:d,a:c]])
    banner=np.full((30,canvas.shape[1],3),247,dtype="u1")
    cv2.putText(banner,f"{key} {arm} | truth left | prediction right", (7,20),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1,cv2.LINE_AA)
    cv2.imwrite(str(folder/f"{key.replace('/','_')}_{arm}_{region['case_region']}.jpg"),np.vstack([banner,canvas]),[cv2.IMWRITE_JPEG_QUALITY,91])

def development_depth(camera, host_z, trial_z, region):
    h,w=camera["rgb"].shape[:2]
    scale=np.array([w/region["shape"][0], h/region["shape"][1]])
    mask=np.zeros((h,w),dtype="u1")
    cv2.fillPoly(mask,[np.rint(np.asarray(region["roi"])*scale).astype("i")],1)
    z=camera["z"]
    comparable=(mask>0)&(z>0)&np.isfinite(z)&np.isfinite(host_z)&np.isfinite(trial_z)
    n=int(comparable.sum())
    if not n:
        return dict(shared_pixels=0,roi_pixels=int(mask.sum()))
    a=np.abs(host_z[comparable]-z[comparable])
    b=np.abs(trial_z[comparable]-z[comparable])
    return dict(shared_pixels=n,roi_pixels=int(mask.sum()),
                host_median_m=float(np.median(a)),trial_median_m=float(np.median(b)),
                host_p90_m=float(np.quantile(a,.9)),trial_p90_m=float(np.quantile(b,.9)))

def main(max_arm, score_folder="score"):
    label=ROOT/"reference/windows_and_equipment.json"
    signed=(ROOT/"reference/reference.sha256").read_text().split()[0]
    if signed!=sha(label):
        raise ValueError("visual reference was altered")
    reference=read(label)["cases"]
    out=ROOT/score_folder
    out.mkdir(exist_ok=True)
    pictures=out/"images"
    pictures.mkdir(exist_ok=True)
    stats=[]
    by_region=[]
    for key in CASE_KEYS:
        h=Host(key)
        cdict={r["i"]:c for r,c in cameras(key)}
        host_cache={}
        for arm in ARMS[:ARMS.index(max_arm)+1]:
            d=ROOT/"results"/key/arm
            na=d/"na.json"
            if na.exists():
                stats.append(dict(key=key,arm=arm,status="not_applicable",reason=read(na)["reason"]))
                continue
            q=read(d/"result.json")
            objs=q["objects"]
            with np.load(d/"mesh.npz",allow_pickle=False) as f:
                mesh=dict(f)
            protected=guard_geometry(key,arm,mesh,h,q)
            seat=[]
            for p in objs:
                t=seat_check(p,h)
                if t is not None:
                    seat.append(dict(id=p["id"],kind=p["kind"],**t))
            final=dict(key=key,arm=arm,status="scoreable",object_count=len(objs),cuts=len(q["openings"]),
                       seats_checked=len(seat),seats_flagged=sum(not p["clear"] for p in seat),
                       rejections=len(q["rejects"]),baseline_mesh_protected=protected,metadata=q["metadata"])
            rows=[]
            cache={}
            for i,reg0 in enumerate(reference[key],1):
                reg=dict(reg0,case_region=i)
                c=cdict[reg["frame"]]
                if reg["frame"] not in cache:
                    cache[reg["frame"]]=house_render(c,mesh,objs)
                if reg["frame"] not in host_cache:
                    host_cache[reg["frame"]]=render(c,h.xyz,h.data["f"])[0]
                trial_depth,ids=cache[reg["frame"]]
                depth_info=development_depth(c,host_cache[reg["frame"]],trial_depth,reg)
                predictions=scope_predictions(c,mesh,objs,ids,reg)
                match=evaluate(reg["items"],predictions,reg["kind"]=="roof")
                image(key,arm,reg,c,ids,reg["items"],predictions,match,pictures)
                rows.append(match)
                by_region.append(dict(key=key,arm=arm,region=i,frame=reg["frame"],type=reg["kind"],items=reg["items"],
                                      predictions=predictions,development_depth=depth_info,**match))
            for k in ("truth","predicted","tp","fp","fn","strict_tp","verified_cut_matches"):
                final[k]=sum(row[k] for row in rows)
            final["class_confusion_pairs"]=sum(len(row["confusions"]) for row in rows)
            final["f1"]=2*final["tp"]/max(1,2*final["tp"]+final["fp"]+final["fn"])
            final["seat_details"]=seat
            stats.append(final)
            print(key,arm,{k:final[k] for k in ("tp","fp","fn","strict_tp","seats_flagged","verified_cut_matches")},flush=True)
    save(out/"results.json",dict(reference_sha=signed,scoring="class and bbox IoU .20 roof/.27 wall, strict .50; center in fixed region, >=8 visible pixels; one-to-one Hungarian",buildings=stats,regions=by_region))
    columns=["key","arm","status","truth","predicted","tp","fp","fn","strict_tp","f1","verified_cut_matches","object_count","cuts","seats_checked","seats_flagged","rejections","baseline_mesh_protected"]
    with (out/"metrics.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(stats)

if __name__=="__main__":
    main(*sys.argv[1:])
