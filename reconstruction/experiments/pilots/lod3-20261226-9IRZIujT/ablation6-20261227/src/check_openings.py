"""Confirm actual apertures in emitted triangle geometry independently of the builder."""
from collections import Counter
import numpy as np
import shapely as sh

from inputs import ROOT, CASE_KEYS, read, save
from geometry import Host

def filled(mesh, pl, sample):
    tri=mesh["xyz"][mesh["f"]]
    near=np.max(np.abs(tri@pl.normal-pl.offset),axis=1)<.037
    local=np.stack([tri[near]@pl.u,tri[near,:,2]],axis=-1)
    polys=sh.polygons(local)
    good=sh.area(polys)>1e-9
    return bool(np.any(sh.covers(polys[good],sh.Point(sample))))

def main():
    outcomes={}
    for key in CASE_KEYS:
        h=Host(key)
        for arm in ("G1","G2","G3"):
            d=ROOT/"results"/key/arm
            if not (d/"result.json").is_file():
                continue
            q=read(d/"result.json")
            with np.load(d/"mesh.npz",allow_pickle=False) as f:
                mesh=dict(f)
            rows=[]
            for o in q["objects"]:
                if o["id"] not in q["openings"]:
                    continue
                geom=o["geom"]
                pl=h.planes[geom["face"]]
                point=np.asarray(geom["xyz"])
                x=point@pl.u
                z=point[2]+geom["h"]*.5
                offsets=((0.,0.),(-.19,-.19),(-.19,.19),(.19,-.19),(.19,.19))
                states=[]
                for sx,sz in offsets:
                    pos=(x+sx*geom["w"],z+sz*geom["h"])
                    states.append(filled(h.data,pl,pos) and not filled(mesh,pl,pos))
                rows.append(dict(id=o["id"],kind=o["kind"],all_checked_points_open=all(states),points_open=sum(states)))
            counts=Counter(row["all_checked_points_open"] for row in rows)
            outcomes[key+"/"+arm]=dict(verified=counts[True],flagged=counts[False],tests=rows)
            print(key,arm,counts[True],counts[False],flush=True)
    save(ROOT/"score/opening_check.json",outcomes)

if __name__=="__main__":
    main()
