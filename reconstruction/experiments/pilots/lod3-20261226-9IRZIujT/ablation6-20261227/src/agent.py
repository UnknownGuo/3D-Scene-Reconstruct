"""Read-only visual review packets and typed, reversible proposal execution."""
from collections import defaultdict
from copy import deepcopy
import sys
import time

import cv2
import numpy as np

from inputs import CASE_KEYS, ROOT, cameras, read, render, save, sha
from geometry import Host, OPEN, ROOF, house_render, projection_box, outline
from pipeline import close, fit_cluster, lift, resolve, write_arm

FRAMES = {
    "village_farm/B082":[19,22,54,71],
    "village_farm/B055":[7,17,23,24,110],
    "plymouth/B004":[45,254,257,1250],
    "b_block/B001":[34,36,37,79],
    "industrial/B045":[108,287,442,457],
    "a_full/B001":[580,679,759,761],
}

def packet():
    out=ROOT/"agent"
    out.mkdir(exist_ok=True)
    for key in CASE_KEYS:
        folder=out/key
        folder.mkdir(parents=True,exist_ok=True)
        base=ROOT/"results"/key
        report=read(base/"G2/result.json")
        deterministic=report["objects"]
        draft=read(base/"pool.json")["candidates"]
        keep_frames=set(FRAMES[key])
        with np.load(base/"G2/mesh.npz",allow_pickle=False) as m:
            mesh=dict(m)
        cdict={r["i"]: c for r,c in cameras(key) if r["i"] in keep_frames}
        export_caps=[]
        for i,c in cdict.items():
            _,ids=house_render(c,mesh,deterministic)
            raw=c["rgb"]
            marked=c["rgb"].copy()
            w,h=raw.shape[1],raw.shape[0]
            colors=np.array([(58,222,80),(255,178,45),(21,175,250),(240,126,236)])
            ok=ids>=0
            marked[ok]=.53*marked[ok]+.47*colors[(ids[ok])%len(colors)]
            targets=[]
            for j,o in enumerate(deterministic):
                yy,xx=np.nonzero(ids==j)
                if len(yy)<18:
                    continue
                x,y,a,b=int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())
                cv2.rectangle(marked,(x,y),(a,b),(28,228,94),2)
                cv2.putText(marked,o["id"],(x,max(13,y-3)),cv2.FONT_HERSHEY_PLAIN,max(1,w/1300),(200,255,70),2,cv2.LINE_AA)
                targets.append(dict(id=o["id"],kind=o["kind"],box_0_1000=[round(x*1000/w),round(y*1000/h),round(a*1000/w),round(b*1000/h)]))
            # Both panels preserve native aspect ratio, coordinate origin and full crop.
            scale=min(1,950/max(w,h))
            W,H=round(w*scale),round(h*scale)
            plain=cv2.resize(raw,(W,H),interpolation=cv2.INTER_AREA)
            label=cv2.resize(marked,(W,H),interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(folder/f"{i}_photo.jpg"),plain,[cv2.IMWRITE_JPEG_QUALITY,91])
            cv2.imwrite(str(folder/f"{i}_g2.jpg"),label,[cv2.IMWRITE_JPEG_QUALITY,91])
            export_caps.append(dict(frame=i,shape=[W,H],active_visible=targets))
        active_ids={o["id"] for o in deterministic}
        rows=[]
        for o in draft:
            vis=[]
            for x in o["views"]:
                if x["frame"] not in cdict:
                    continue
                h,w=cdict[x["frame"]]["rgb"].shape[:2]
                vis.append(dict(frame=x["frame"],box_0_1000=np.rint(np.asarray(x["box"])/[w,h,w,h]*1000).astype(int),score=x["score"]))
            if vis or o["id"] in active_ids:
                rows.append(dict(id=o["id"],kind=o["kind"],evidence_views=o["support"],score=o["score"],
                                 active=o["id"] in active_ids,views=vis))
        save(folder/"packet.json",dict(key=key,presentation_frames=export_caps,candidates=rows,
            scores_are_detector_confidence_not_evaluation=True, reference_visible=False))
        print(key,len(rows),len(export_caps),flush=True)

def same(a,b):
    import json
    from exchange import default
    return json.dumps(a,sort_keys=True,default=default)==json.dumps(b,sort_keys=True,default=default)

def improved(h,key,model,decision,frames):
    base=ROOT/"results"/key
    draft=deepcopy(read(base/"pool.json")["candidates"])
    before=read(base/"G2/result.json")
    # Keep all G2 candidates available so an audit action can reactivate a
    # previously filtered low-confidence target without touching the base.
    pool={o["id"]:o for o in draft}
    cdict={r["i"]:c for r,c in cameras(key)}
    h.roof_index_set=set(h.roof_ids.tolist())
    maps={}
    current={o["id"]:o for o in before["objects"]}
    audit=[]
    for index, action in enumerate(decision,1):
        a=action.get("action")
        k=action.get("kind")
        target=action.get("id")
        reason=action.get("reason","")
        record=dict(action=action,status="rollback")
        claimed=set(action.get("inspected_frames",[]))
        if not str(reason).strip() or len(claimed) < 2 or not claimed.issubset(set(frames) & cdict.keys()):
            record["why"]="missing approved camera evidence"
            audit.append(record)
            continue
        revised=deepcopy(pool)
        if a=="remove" and target in current:
            revised[target]["active"]=False
        elif a in {"restore","reclassify"} and target in pool:
            o=revised[target]
            if o["support"]<2:
                record["why"]="reserve did not have two registered views"
                audit.append(record)
                continue
            if a=="reclassify":
                if k not in OPEN|ROOF or (o["kind"] in OPEN)!=(k in OPEN):
                    record["why"]="unsupported host role change"
                    audit.append(record)
                    continue
                o["kind"]=k
            o["active"]=True
        elif a=="add" and k in {"window","door"}|ROOF:
            target=f"A{index:03}"
            supplies={}
            for mark in action.get("marks",[]):
                i=int(mark.get("frame",-1))
                if i not in claimed or i in supplies:
                    continue
                if i not in maps:
                    c=cdict[i]
                    maps[i]=render(c,h.xyz,h.data["f"])
                c=cdict[i]
                width,height=c["rgb"].shape[1],c["rgb"].shape[0]
                box=np.asarray(mark.get("box",[]),float)
                if box.shape!=(4,) or np.any(box<0) or np.any(box>1000):
                    continue
                lifted=lift(h,c,*maps[i],dict(kind=k,frame=i,box=(box/1000*[width,height,width,height]).tolist(),score=.41,label=k))
                if lifted is not None:
                    supplies[i]=lifted
            selected=[]
            for m in supplies.values():
                pack=[n for n in supplies.values() if n is m or close(n,m)]
                if len(pack)>len(selected):
                    selected=pack
            if len(selected)<2:
                record["why"]="no two geometrically compatible approved views"
                audit.append(record)
                continue
            g=fit_cluster(h,selected)
            revised[target]=dict(id=target,kind=k,active=True,geom=g,score=.41,support=len(selected),
                                 status="agent_edit",views=[dict(frame=m["frame"],box=m["box"],score=m["score"]) for m in selected])
        else:
            record["why"]="unknown action or target"
            audit.append(record)
            continue
        updated,rejects=resolve(h,list(revised.values()))
        after={o["id"]:o for o in updated}
        changed=set(after)^set(current)
        if changed-{target}:
            record.update(why="unrequested candidate affected",changed=sorted(changed))
        elif a=="remove" and target in after:
            record["why"]="removal rejected"
        elif a!="remove" and target not in after:
            record["why"]=next((r["why"] for r in rejects if r["id"]==target),"not accepted")
        elif target in after and target in current and after[target]["kind"]==current[target]["kind"] and a!="reclassify":
            record["why"]="no change"
        else:
            record.update(status="accepted",target=target)
            pool=revised
            current=after
        audit.append(record)
    generated,rejections=resolve(h,list(pool.values()))
    return generated,audit,rejections

def apply(decision_name="decisions.json", arm="G3"):
    folder=ROOT/"agent"
    decision=read(folder/decision_name)
    if set(decision["cases"])!=set(CASE_KEYS):
        raise ValueError("decision roster must name all 6 targets")
    for key in CASE_KEYS:
        record=decision["cases"][key]
        if record.get("packet_sha256") != sha(folder / key / "packet.json"):
            raise ValueError(f"{key} review packet digest mismatch")
        if len(record["actions"])>45:
            raise ValueError("too many local edits")
        start=time.monotonic()
        h=Host(key)
        active,audit,reject=improved(h,key,decision["model"],record["actions"],FRAMES[key])
        write_arm(h,arm,active,reject,metadata=dict(model=decision["model"],decision_sha=sha(folder/decision_name),
                    decision_notes=record.get("notes",""),actions=audit,actions_accepted=sum(x["status"]=="accepted" for x in audit),
                    geometry_s=time.monotonic()-start))
        print(key,"review",len(audit),"accepted",sum(x["status"]=="accepted" for x in audit),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="packet":packet()
    elif sys.argv[1]=="apply":apply(*sys.argv[2:])
    else:raise ValueError(sys.argv[1])
