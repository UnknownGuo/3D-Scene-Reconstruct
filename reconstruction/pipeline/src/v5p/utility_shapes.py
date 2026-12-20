"""Fit only metric multi-view vehicle silhouettes. No 3D points imported from evaluation."""
from basis import *
from cars import bilinear, rot, delta
from transport import CHOICES
import cv2
def solve(s):
    root=target(s);d,mp,c,dp,fs=sources(s);o,shape=properties(rect(s))
    meta={q['key']:q for q in load(root/'proposal_index.json')}
    items=load(root/'small_masks.json');t=load(root/'triage.json')
    a=np.load(baseline(s)/'land.npz')
    records=defaultdict(list)
    for q in items:
        key=q['key'];ref=meta[key];n=q['name'];f=fs[n]
        center=np.array(ref['center'])
        uv,t0,ok=project(np.array([np.r_[o+center,ref['z']]]),f)
        assert ok[0] and n in mp
        edge=np.array(q['outline'])
        # Never infer full dimensions from a truncated regional mask.
        if edge.min()<1 or edge.max()>334 or q['quality']<.72:continue
        pixels=np.rint(uv[0])+((edge+.5)/336-.5)*q['size']
        z=bilinear(a['dtm'],center[None])[0]+.82
        xy=camxy(pixels,f,z)-o
        (x,y),(L,W),theta=cv2.minAreaRect(xy.astype('f'))
        if W>L:L,W,theta=W,L,theta+90
        rel=np.linalg.norm(np.array([x,y])-center)
        fill=cv2.contourArea(xy.astype('f'))/max(.001,L*W)
        if not(1.95<L<8.8 and .78<W<3.8 and L/W>1.21 and fill>.44 and rel<2.15):continue
        ang=np.radians(theta%180)
        records[key].append(dict(frame=n,position=[x,y],angle=ang,length=L,width=W,fill=fill,det=q['score'],quality=q['quality'],file=q['mask_file']))
    inv={}
    for key,rows in sorted(records.items()):
        ref=meta[key];pos=np.array([p['position'] for p in rows]);angles=np.array([p['angle'] for p in rows])
        clusters=[]
        for i,k in enumerate(rows):
            keep=(np.linalg.norm(pos-pos[i],axis=1)<1.12)&(delta(angles,angles[i])<.41)
            group=[r for r,v in zip(rows,keep) if v]
            clusters.append((int(keep.sum()),float(sum(r['det'] for r in group)),group))
        group=max(clusters,key=lambda item:item[:2])[2]
        center=np.median([q['position'] for q in group],axis=0)
        yaw=np.angle(sum(np.exp(2j*r['angle'])*r['det'] for r in group))*.5
        L,W=np.percentile([[r['length'],r['width']] for r in group],35,axis=0)
        W=max(.92,W-.14)
        assert len(set(q['frame'] for q in group))==len(group)
        dep=np.array([fs[r['frame']][2] for r in group])-np.r_[center+o,ref['z']]
        directions=dep/np.linalg.norm(dep,axis=1,keepdims=True)
        spread=np.rad2deg(np.arccos(np.clip((directions@directions.T).min(),-1,1)))
        result=dict(n=len(group),frames=[q['frame'] for q in group],center=center,yaw=np.degrees(yaw),measured=[L,W],angle_span=spread,src=group,shift=float(np.linalg.norm(center-ref['center'])))
        inv[key]=result
        if (ref['status'] in ['extra','candidate'] or len(ref['frames'])<4) and (len(group)>1 or key.startswith('V')):
            print(key,len(group),round(spread,1),np.round([L,W],1),np.round(center,1),round(result['shift'],1),round(np.degrees(yaw),1))
    save(root/'small_shapes.json',inv);print(s,len(items),len(inv),flush=True)
if __name__=='__main__':
    for s in get_sites():solve(s)
