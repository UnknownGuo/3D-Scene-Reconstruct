"""Check original rays with and without nearby occluders. Pairwise conservative
new losses veto protected neighbours. Never change the original ray population."""
from topology_base import *
import registered as rg,views
from pixelcheck import render,rays,measures
import time,traceback
COUNTERS=('n','hits','missing','within30','within50','within80')
def proposal_sites(site,branch="extent"):
    return {v['id']:v for d in sorted((P2/branch/site).glob('B*/result.json'))if (v:=load(d))['choice']}
def variant(v):return v['variants'][v['choice']]
def affected(cam,tri):
    v=tri[0];h,w=cam['shape'];p,z=views.project(cam,v)
    if z.max()<=0:return False
    if z.min()<=0:return True
    return bool((p.min(0)<[w+1,h+1]).all()and(p.max(0)>-1).all())
def scan_neighbours(s,k,c,kept,base,proposals,possible,cams,control,out):
    rows=cams.rows(c);frames=[];logs={}
    for row in rows:
        cam,_=views.read(row)
        tests=[j for j in possible if affected(cam,base[j]) or affected(cam,proposals[j])]
        if not tests:
            frames.append(dict(n=0,raw=row['raw'],role=row['role'],projected=[]));continue
        y,x,z,_=rays(c,cam)
        frames.append(dict(n=len(z),raw=row['raw'],role=row['role'],projected=tests))
        if len(z)==0:continue
        parent=render(cam,*base[k])[0][y,x]
        valid=np.isfinite(parent);e0=abs(parent-z)
        for j in tests:
            old=render(cam,*base[j])[0][y,x]
            new=render(cam,*proposals[j])[0][y,x]
            close=(np.isfinite(old)|np.isfinite(new))&valid
            if not close.any():continue
            # Restrict these supplementary counts to rays reaching the protected
            # neighbour itself. A newly created foreground cannot fill its miss.
            p0=abs(np.minimum(parent,old)-z);p1=abs(np.minimum(parent,new)-z)
            store=logs.setdefault(j,{role:Counter()for role in ROLES})[row['role']]
            store['projected']+=len(z);store['coincident']+=int(close.sum())
            store['closer']+=int(np.sum(close&(new<np.minimum(parent,old)-.001)))
            for cut in CUTS:
                before=close&(p0<=cut/100.);now=close&(p1<=cut/100.)
                store['delta_%s'%cut]+=int(now.sum()-before.sum())
                store['lost_%s'%cut]+=int(np.sum(before&~now))
                store['gained_%s'%cut]+=int(np.sum(now&~before))
    original=selected_inputs(s,k)
    detail={}
    for j in possible:
        pair=logs.get(j,{});losses=[];delta=[]
        for role in ROLES:
            for h in CUTS:
                a=pair.get(role,{})
                if a.get('delta_'+str(h),0)<0:delta.append([role,h])
                if a.get('lost_'+str(h),0)>0:losses.append([role,h])
        detail[j]=dict(counts=pair,declines=delta,new_losses=losses,guard=bool(delta),protected=kept)
    save(out/(k+'.json'),dict(pairs=detail,frames=frames,source_counts={q:original[q]['review11'] for q in ROLES}))
    return detail
def run(branch='extent'):
    s=os.environ['SITE'];validate_checkpoint(s);inv=load('inventory.json')
    ctrl,base,sc=scene11(s,bundles('.'));candidates=proposal_sites(s,branch)
    dest=P2/'analysis'/('neighbours'if branch=='extent'else 'neighbours_'+branch)/s;dest.mkdir(exist_ok=True,parents=True)
    diag={};polys={k:sh.from_geojson(inv[k]['roof'])for k in ctrl}
    if candidates:
        cam=rg.Cameras();t=time.monotonic();proposals={k:combine(read_parts(P2/variant(v)['artifact'])) for k,v in candidates.items()}
        shapes={k:sh.from_geojson(load(P2/branch/s/k/'outline.json')['roof'])for k in candidates}
        keep={k:combine(v)for k,v in base.items()}
        # Every protected ID in an affected scene plus adjacent unprotected
        # targets. Screen by projection at full focal length, all original frames.
        for k,c in ctrl.items():
            protected=c['high_group']=='high'
            near=[j for j,q in shapes.items() if j!=k and (protected or min(polys[j].distance(polys[k]),q.distance(polys[k]))<6.0)]
            if not near:continue
            diag[k]=scan_neighbours(s,k,inv[k],protected,keep,proposals,near,cam,ctrl,dest)
            print(s,k,protected,len(near),[u for u,r in diag[k].items()if r['guard']],round(time.monotonic()-t,1),flush=True)
        save(dest/'consumed.json',cam.receipts)
    save(dest/'checks.json',diag)
if __name__=='__main__':run(*sys.argv[1:])
