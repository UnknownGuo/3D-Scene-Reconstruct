"""Four-arm LoD3 pilot. The development reference is consumed only by score.py."""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from inputs import CASE_KEYS, ROOT, V4, cameras, projection, read, render, save, sha
from geometry import OPEN, ROOF, SIZES, Z, Host, Recheck, add_opening, compile_holes, outline, part, projection_box, roofs_geometry, unit

def iou(a,b):
    p=np.maximum(a[:2],b[:2])
    q=np.minimum(a[2:],b[2:])
    inter=np.prod(np.maximum(q-p,0.))
    return float(inter/max(1e-9,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))

def legacy(key):
    old=V4/"delivery/envelope"/key
    assem=old/"assembly.json"
    if not assem.exists():
        return None,[],None
    with np.load(old/"geometry.npz",allow_pickle=False) as mesh:
        host=dict(xyz=mesh["v"],f=mesh["f"])
    data=read(assem)
    objects=[]
    for o in data["objects"]:
        if not o["active"]:
            continue
        k=o["kind"]
        ev=o.get("evidence",{})
        o["cut"]=ev.get("recess")=="trimmed exterior skin"
        if k in OPEN and "anchors" in ev and "height" in ev:
            a,b=np.asarray(ev["anchors"])
            p=np.array([0.,0.,ev["height"]])
            o["quad"]=np.stack([a,b,b+p,a+p])
        elif k=="framed_window" and "anchors" in ev and "height" in ev:
            a,b=np.asarray(ev["anchors"])
            p=np.array([0.,0.,ev["height"]])
            o["quad"]=np.stack([a,b,b+p,a+p])
        objects.append(o)
    return host,objects,{"assembly_sha":sha(assem),"geometry_sha":sha(old/"geometry.npz")}

def reseat(o,h):
    """Reproject the unchanged old category/dimensions, preserving fitted parts where possible."""
    out=deepcopy(o)
    ev=out.get("evidence",{})
    if o["kind"] in OPEN and "quad" in o and "plane_normal" in ev:
        a,b,c,d=np.asarray(o["quad"])
        w=float(np.linalg.norm(a-b))
        ht=float(np.linalg.norm(a-d))
        old_n=np.asarray(ev["plane_normal"])
        match=h.nearest_wall(.5*(a+b),old_n,w,ht,.95)
        if match is None:
            return None,"wall_surface_unbound"
        _,plane,p=match
        basis0=np.c_[unit(np.cross(Z,old_n)),Z,old_n]
        basis1=np.c_[plane.u,Z,plane.normal]
        rotation=basis1@basis0.T
        origin=.5*(a+b)
        out["quad"]=(np.asarray(o["quad"])-origin)@rotation.T+p
        for q in out["parts"]:
            q["pos"]=(np.asarray(q["pos"])-origin)@rotation.T+p
            q["rotation"]=rotation@np.asarray(q["rotation"])
        out["geom"]=dict(face=plane.gid,xyz=p,w=w,h=ht)
        return out,None
    contacts=np.asarray(o.get("contacts",[]))
    if o["kind"] in ROOF and len(contacts):
        base=contacts[:,0]
        ceilings=[h.roof(p[:2]) for p in base]
        if any(x is None for x in ceilings):
            return None,"roof_foot_unbound"
        heights=np.array([x[0] for x in ceilings])
        delta=heights-base[:,2]
        # Translate the original body and rebuild each short interface at its own elevation.
        shift=float(delta.max())
        out["parts"]=[p for p in out["parts"] if p["name"] not in {"stand","foot"}]
        for p in out["parts"]:
            p["pos"]=np.asarray(p["pos"])+shift*Z
        clearance=Recheck.parts_clearance(out["parts"],h)
        if np.isfinite(clearance) and clearance<-.025:
            extension=-clearance+.008
            shift+=extension
            for p in out["parts"]:
                p["pos"]=p["pos"]+extension*Z
            clearance=Recheck.parts_clearance(out["parts"],h)
        pts=[]
        for (floor,end),z,s in zip(contacts,heights,ceilings):
            floor=floor.copy()
            floor[2]=z
            end=end+shift*Z
            gap=end[2]-z
            maximum=max(1.2,float(end[2]-shift)-contacts[len(pts),0,2]+.30)
            if not .012<gap<maximum or np.linalg.norm(end[:2]-floor[:2])>.04:
                return None,"large_or_invalid_adaptation"
            n=s[1]
            u=unit(np.array([1.,0.,-n[0]/n[2]]))
            out["parts"].append(part("foot",floor+n*.009,[.12,.12,.018],np.c_[u,np.cross(n,u),n]))
            out["parts"].append(part("stand",.5*(floor+end),[.060,.060,gap]))
            pts.append([floor,end])
        out.update(contacts=pts,clearance_m=clearance,seat_shift_m=shift,cut=False)
        return out,None
    return None,"outside_pilot_or_unsupported_family"

def pixel_ray(c,uv):
    u=np.asarray(uv,float)
    return np.c_[u,np.ones(len(u))]@np.linalg.inv(c["K"]).T@c["R"]

def fit_wall(camera, pl, box):
    x,y,u,v=box
    pixel=np.array([[x,y],[u,y],[u,v],[x,v]])
    rays=pixel_ray(camera,pixel)
    n=pl.normal
    denom=rays@n
    if np.any(np.abs(denom)<.16):
        return None
    t=(pl.offset-camera["C"]@n)/denom
    if np.any(t<=.01):
        return None
    pts=camera["C"]+t[:,None]*rays
    midpoint=np.array([[(x+u)/2,(y+v)/2]])
    central_ray=pixel_ray(camera,midpoint)[0]
    central_t=(pl.offset-camera["C"]@n)/(central_ray@n)
    center=camera["C"]+central_t*central_ray
    step=.025
    test=np.stack([center, center+step*pl.u, center+step*Z])
    image=projection(camera,test)[0]
    # A camera can be rolled by 90 degrees. Fit metric width/height from
    # both image axes of the local projection, not top/bottom box edges.
    jacobian=(image[1:]-image[0]).T/step
    unsigned=np.abs(jacobian)
    extent=np.array([u-x,v-y])
    condition=np.linalg.cond(unsigned)
    if condition<12:
        measured=np.linalg.solve(unsigned,extent)
    else:
        measured=np.array([-1.,-1.])
    if np.any(measured<=0):
        measured=np.array([np.ptp(pts@pl.u),np.ptp(pts[:,2])])*.74
    w,h=measured
    return float(w),float(h),float(center@pl.u),float(center[2]-h/2)


def lift(h,c,depth,face,d):
    box=np.asarray(d["box"],float)
    x,y,u,v=box
    w,hpx=c["rgb"].shape[1],c["rgb"].shape[0]
    if u-x<5 or v-y<5 or not (0<=x<u<=w and 0<=y<v<=hpx):
        return None
    uv=np.stack(np.meshgrid(np.linspace(x+.28*(u-x),x+.72*(u-x),3),np.linspace(y+.29*(v-y),y+.71*(v-y),3)),axis=-1).reshape(-1,2)
    bx,by=np.floor(uv).astype(int).T
    faceids=face[by,bx]
    ok=faceids>=0
    if ok.sum()<4:
        return None
    z=depth[by,bx]
    observed=c["z"][by,bx]
    available=np.isfinite(observed)&(observed>0)&ok
    if available.sum()>=4 and np.median(z[available]-observed[available])>(.95 if d["kind"] in OPEN else 2.2):
        return None
    visible_ids=faceids[ok]
    if d["kind"] in OPEN:
        wall_ids=[i for i in visible_ids if int(h.groups[i]) in h.planes]
        if len(wall_ids)<4:
            return None
        gid=Counter(int(h.groups[i]) for i in wall_ids).most_common(1)[0][0]
        pl=h.planes[gid]
        fit=fit_wall(c,pl,box)
        if fit is None:
            return None
        width,height,s,lo=fit
        if not (.20<width<5.8 and .23<height<5.5):
            return None
        candidate=shbox(s,lo,width,height)
        if pl.region.intersection(candidate).area/candidate.area<.78:
            return None
        p=s*pl.u+lo*Z+pl.offset*pl.normal
        return dict(d,geom=dict(face=gid,xyz=p,w=width,h=height),center=p+Z*height/2,ray=None)
    roof_ids=[int(i) for i in visible_ids if i in h.roof_index_set]
    if len(roof_ids)<4:
        return None
    i=Counter(roof_ids).most_common(1)[0][0]
    n=h.normals[i]
    base=np.median(z[ok])
    A=c["C"]
    d0=unit(pixel_ray(c,[[.5*(x+u),.5*(y+v)]])[0])
    xyz=A+pixel_ray(c,uv[ok])*z[ok,None]
    support=np.median(xyz,axis=0)
    if available.sum()>=4:
        cloud=A+pixel_ray(c,uv[available])*observed[available,None]
        seen=np.median(cloud,axis=0)
        rs=h.roof(seen[:2])
        if rs is not None and -.12 < seen[2]-rs[0] < 1.9 and np.linalg.norm(seen[:2]-support[:2])<1.55:
            support=seen
    r=h.roof(support[:2])
    if r is None:
        return None
    # Infer a footprint aligned to the visible roof bearing, not the camera-image axes.
    edge=h.tri[i,1]-h.tri[i,0]
    edges=np.diff(h.tri[i][[0,1,2,0]],axis=0)
    usable=edges[np.abs(edges[:,2])<.24*np.maximum(np.linalg.norm(edges[:,:2],axis=1),.01)]
    if len(usable):
        edge=usable[np.argmax(np.linalg.norm(usable[:,:2],axis=1))]
    u0=unit(edge[:2])
    if np.linalg.norm(u0)<.5:
        return None
    v0=np.array([-u0[1],u0[0]])
    # Project an inner rectangle to avoid perspective inflation and cast-shadow extent.
    corners=np.array([[x,y],[u,y],[u,v],[x,v]])
    rays=pixel_ray(c,corners)
    t=(n@h.tri[i,0]-n@A)/(rays@n)
    if not np.isfinite(t).all() or min(t)<=0:
        return None
    plane_xy=(A+t[:,None]*rays)[:,:2]
    span0=np.ptp(plane_xy@u0)*.80
    span1=np.ptp(plane_xy@v0)*.80
    if span1>span0:
        u0=v0
        span0,span1=span1,span0
    lw,hw,ll,hl=SIZES[d["kind"]]
    if not (lw*.65<span0<hw*1.75 and ll*.65<span1<hl*1.75):
        return None
    return dict(d,geom=dict(xyz=[*support[:2],r[0]],face=r[2],base=r[0],
                            w=float(np.clip(span0,lw,hw)),l=float(np.clip(span1,ll,hl)),
                            angle=float(np.arctan2(u0[1],u0[0]))),
                center=support,ray=[A,d0])

def shbox(s,z,w,h):
    import shapely as sh
    return sh.box(s-w/2,z,s+w/2,z+h)

def close(a,b):
    if a["kind"]!=b["kind"]:
        return False
    x,y=a["geom"],b["geom"]
    if a["kind"] in OPEN:
        if x["face"]!=y["face"]:
            return False
        ax,ay=np.asarray(a["center"]),np.asarray(b["center"])
        return np.linalg.norm(ax[:2]-ay[:2]) < (.15+.48*min(x["w"],y["w"])) and abs(ax[2]-ay[2])<(.14+.45*min(x["h"],y["h"]))
    return np.linalg.norm(np.asarray(x["xyz"])[:2]-np.asarray(y["xyz"])[:2]) < (.27+.35*min(x["l"],y["l"]))

def triangulate(rays):
    options=[]
    for (oa,da),(ob,db) in combinations(rays,2):
        if da@db > .995:
            continue
        a,b=np.linalg.lstsq(np.c_[da,-db],ob-oa,rcond=None)[0]
        if min(a,b)<.1:
            continue
        A,B=oa+a*da,ob+b*db
        err=np.linalg.norm(A-B)
        if err<.37:
            options.append((A+B)/2)
    return np.median(options,axis=0) if options else None

def fit_cluster(h,group):
    p=group[0]
    g=deepcopy(p["geom"])
    k=p["kind"]
    g["xyz"]=np.median([a["geom"]["xyz"] for a in group],axis=0)
    g["w"]=float(np.median([a["geom"]["w"] for a in group]))
    if k in OPEN:
        g["h"]=float(np.median([a["geom"]["h"] for a in group]))
    else:
        g["l"]=float(np.median([a["geom"]["l"] for a in group]))
        r=triangulate([a["ray"] for a in group])
        if r is not None and np.linalg.norm(r[:2]-g["xyz"][:2])<.92:
            seat=h.roof(r[:2])
            if seat and -.12<r[2]-seat[0]<2.0:
                g["xyz"]=np.array([*r[:2],seat[0]])
                g.update(base=seat[0],face=seat[2],triangulated_center=r)
    return g

def proposal_candidates(h,camera_list,detections):
    cdict={r["i"]:c for r,c in camera_list}
    h.roof_index_set=set(h.roof_ids.tolist())
    where=defaultdict(list)
    for row in detections:
        where[row["frame"]].append(row)
    observations=[]
    for i,c in cdict.items():
        depth,ids=render(c,h.xyz,h.data["f"])
        chosen=[]
        for det in sorted(where[i],key=lambda x:-x["score"]):
            if len(chosen)>=165:
                break
            if any(p["kind"]==det["kind"] and iou(np.asarray(p["box"]),np.asarray(det["box"]))>.52 for p in chosen):
                continue
            a=lift(h,c,depth,ids,det)
            if a is not None:
                chosen.append(a)
        observations.extend(chosen)
    pool=[]
    for p in sorted(observations,key=lambda q:-q["score"]):
        hit=[g for g in pool if p["frame"] not in {a["frame"] for a in g} and close(g[0],p)]
        if hit:
            hit[0].append(p)
        elif not any(close(g[0],p) and any(p["frame"]==a["frame"] for a in g) for g in pool):
            pool.append([p])
    out=[]
    for i,group in enumerate(pool):
        p=group[0]
        geom=fit_cluster(h,group)
        avg=float(np.mean([a["score"] for a in group]))
        k=p["kind"]
        vote=len(group)
        minimum=.25 if k in OPEN else .27
        supported=vote>=2 and avg>=minimum and p["score"]>=.29
        # A suspended door without access is left unresolved in the deterministic arm.
        if k=="door":
            minz=h.xyz[:,2].min()
            if geom["xyz"][2]-minz>1.65:
                supported=False
        out.append(dict(id=f"M{i+1:04d}",kind=k,geom=geom,score=avg,active=supported,
                        views=[dict(frame=a["frame"],box=a["box"],score=a["score"]) for a in group],
                        support=vote,status="multiview" if supported else "reserve"))
    return out

def resolve(h, pool):
    active=[]
    rejects=[]
    for c in sorted((a for a in pool if a["active"]),key=lambda q:(-q["support"],-q["score"],q["id"])):
        o=deepcopy(c)
        g=o["geom"]
        if o["kind"] in OPEN:
            if o["kind"]=="door" and g["xyz"][2]-h.xyz[:,2].min()>1.65:
                rejects.append(dict(id=o["id"],why="unsupported_door_elevation"))
                continue
            add_opening(o,h,g,cut=True)
        elif not roofs_geometry(o,h,g):
            rejects.append(dict(id=o["id"],why="incompatible_roof_support"))
            continue
        clash=False
        for other in active:
            p=np.asarray(g["xyz"])
            q=np.asarray(other["geom"]["xyz"])
            if (o["kind"] in OPEN)!=(other["kind"] in OPEN):
                continue
            if o["kind"] in OPEN:
                if g["face"]!=other["geom"]["face"]:
                    continue
                pl=h.planes[g["face"]]
                a=shbox(p@pl.u,p[2],g["w"],g["h"])
                b=shbox(q@pl.u,q[2],other["geom"]["w"],other["geom"]["h"])
                if a.intersection(b).area>.32*min(a.area,b.area):clash=True
            else:
                dist=np.linalg.norm(p[:2]-q[:2])
                if dist<max(.16,min(g["l"],other["geom"]["l"])*.48):clash=True
            if clash:
                break
        if clash:
            rejects.append(dict(id=o["id"],why="competing_same_location"))
            continue
        active.append(o)
    return active,rejects

def write_arm(h, arm, objs, rejects=(), metadata=None, old_mesh=None):
    folder=ROOT/"results"/h.key/arm
    folder.mkdir(parents=True,exist_ok=True)
    if old_mesh is not None:
        mesh=old_mesh
        applied=set(o["id"] for o in objs if o.get("cut"))
    else:
        mesh,applied=compile_holes(h,objs)
        for o in objs:
            if o.get("cut") and o["id"] not in applied:
                if not arm.startswith("G1"):
                    add_opening(o,h,o["geom"],cut=False)
                elif "geom" in o:
                    add_opening(o,h,o["geom"],cut=False)
                o["cut"]=False
    np.savez_compressed(folder/"mesh.npz",**mesh)
    save(folder/"result.json",dict(key=h.key,arm=arm,objects=objs,rejects=list(rejects),
                                  openings=sorted(applied),metadata=metadata or {}))
    print(h.key,arm,len(objs),"cuts",len(applied),"rejects",len(rejects),flush=True)

def main(arm):
    for key in CASE_KEYS:
        h=Host(key)
        start=time.monotonic()
        if arm=="G0G1":
            host0,base,meta=legacy(key)
            if host0 is None:
                for g in ("G0","G1"):
                    dest=ROOT/"results"/key/g
                    dest.mkdir(parents=True,exist_ok=True)
                    save(dest/"na.json",dict(key=key,reason="outside frozen V4 population"))
                print(key,"G0 G1 not applicable",flush=True)
                continue
            write_arm(h,"G0",base,metadata=meta,old_mesh=host0)
            out,rej=[],[]
            for a in base:
                o,error=reseat(a,h)
                if o is None:
                    rej.append(dict(id=a["id"],kind=a["kind"],why=error))
                else:
                    out.append(o)
            write_arm(h,"G1",out,rej,metadata=dict(method="fixed legacy candidates, reattach only",elapsed_s=time.monotonic()-start))
        elif arm=="G2":
            d=read(ROOT/"inputs"/key/"detections.json")
            pool=proposal_candidates(h,list(cameras(key)),d["rows"])
            p=ROOT/"results"/key/"pool.json"
            save(p,dict(key=key,candidates=pool))
            active,reject=resolve(h,pool)
            write_arm(h,"G2",active,reject,metadata=dict(detector_s=d["seconds"],geometry_s=time.monotonic()-start,detector=d["model"],device=d["device"],proposals=len(pool)))
        else:
            raise ValueError(arm)

if __name__=="__main__":
    main(sys.argv[1])
