"""Locate misses along the detector-to-geometry chain without tuning the scored arms."""
from collections import Counter
from inputs import ROOT, CASE_KEYS, cameras, read, save
from pipeline import iou
from geometry import OPEN
import numpy as np

def run():
    refs=read(ROOT/"reference/windows_and_equipment.json")["cases"]
    result={}
    for key in CASE_KEYS:
        d=read(ROOT/"inputs"/key/"detections.json")
        pool=read(ROOT/"results"/key/"pool.json")["candidates"]
        geom=read(ROOT/"results"/key/"G2/result.json")
        emitted={o["id"] for o in geom["objects"]}
        sizes={r["i"]:im["rgb"].shape[:2] for r,im in cameras(key)}
        matches=[]
        for region in refs[key]:
            frame=region["frame"]
            H,W=sizes[frame]
            scale=np.array([region["shape"][0]/W,region["shape"][1]/H]*2)
            threshold=.20 if region["kind"]=="roof" else .27
            for row in region["items"]:
                kind,box=row[0],np.asarray(row[1:])
                guesses=sorted(((r["kind"],iou(box,np.asarray(r["box"])*scale),r["score"])
                                for r in d["rows"] if r["frame"]==frame),key=lambda x:-x[1])
                raw=next((g for g in guesses if g[0]==kind and g[1]>=threshold),None)
                other=next((g for g in guesses if g[0]!=kind and g[1]>=threshold),None)
                geometry=[]
                for p in pool:
                    for view in p["views"]:
                        if p["kind"]!=kind or view["frame"]!=frame:
                            continue
                        overlap=iou(box,np.asarray(view["box"])*scale)
                        if overlap>=threshold:
                            geometry.append(dict(candidate=p["id"],support=p["support"],visible_in_build=p["id"] in emitted,
                                                 iou=overlap))
                matches.append(dict(kind=kind,frame=frame,box=box,raw=raw,wrong_label=other,fused_candidates=geometry))
        result[key]={"counts":{
            "labels":len(matches),"matching_raw":sum(m["raw"] is not None for m in matches),
            "only_other_label":sum(m["raw"] is None and m["wrong_label"] is not None for m in matches),
            "matching_fused_pool":sum(bool(m["fused_candidates"]) for m in matches),
            "matching_fused_retained":sum(any(p["visible_in_build"] for p in m["fused_candidates"]) for m in matches)},
            "targets":matches,
            "detector_classes":Counter(r["kind"] for r in d["rows"]),
            "proposal_classes":Counter(r["kind"] for r in pool),
            "retained_classes":Counter(r["kind"] for r in geom["objects"])}
        print(key,result[key]["counts"],result[key]["retained_classes"],flush=True)
    save(ROOT/"score/detector_diagnostic.json",result)

if __name__=="__main__":
    run()
