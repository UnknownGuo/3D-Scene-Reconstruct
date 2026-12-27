"""Signed development depth on a locked target domain and independent scene context.
Scores stay in pixel space. The extra map uses a single count per occupied voxel,
with one vote per camera, and 6-neighbour connectivity in the local site frame.
"""
from topology_base import *
from jointfit import checked
from policy import O
import registered as rg,views
from pixelcheck import render,rays,measures
import itertools,traceback
branch=os.getenv('SHAPE_MODE','linked')
domain='conflicts' if branch=='linked' else 'movable_rim'
def classify(z,d,tau=.30):
    valid=np.isfinite(z)&(z>0)
    q=np.zeros(len(z),np.int8);ok=valid&np.isfinite(d)
    q[valid&~ok]=4;q[ok]=1
    q[ok&(z-d>tau)]=2 # model hit before the depth: possible free space conflict
    q[ok&(d-z>tau)]=3 # nearer measurement: missing surface / foreground
    return q
def coords(cam,x,y,z):
    return (np.c_[x+.5,y+.5,np.ones(len(x))]@np.linalg.inv(cam['K']).T*z[:,None])@cam['R']+cam['C']
def count(q):return dict(zip(['unknown','match','too_near','too_far','miss'],np.bincount(q,minlength=5).tolist()))
def clusters(votes):
    keys={a for a,v in votes.items() if v>=2}
    total=len(keys);patch=0;area=0
    while keys:
        queue=[keys.pop()];pts=set(queue);xy=set()
        while queue:
            p=queue.pop();xy.add(p[:2])
            for j in range(3):
                for d in [-1,1]:
                    n=p[:j]+(p[j]+d,)+p[j+1:]
                    if n in keys:keys.remove(n);pts.add(n);queue.append(n)
        patch=max(patch,len(pts));area=max(area,len(xy))
    return dict(multiview_voxels=total,largest_voxels=patch,max_xy_m2=area/16)
def context(db,sets,ignored):
    meshes=[];keys=[]
    for uid in db[2][0]:
        meta=db[0][uid];k=meta['parent_id']
        if meta['cls']=='building' and k in sets:continue
        meshes.append(part(db,uid));keys.append(uid)
    for k,obj in sets.items():
        if k not in ignored:meshes.append(combine(obj));keys.append(k)
    return rg.fuse(meshes),np.repeat(np.arange(len(keys)),[len(f) for v,f in meshes]),keys
def frame_map(cam,c,other,tests,states,obs,output):
    z0=cam['z'];h,w=z0.shape
    y,x=np.nonzero((z0>0)&np.isfinite(z0));z=z0[y,x];xyz=coords(cam,x,y,z)
    P=sh.from_geojson(c['roof'])
    # Common local buffer also captures facade, ground, street and new misses.
    ix=sh.contains_xy(P.buffer(2.),*xyz[:,:2].T)&(xyz[:,2]>c['base']-3.)
    y,x,z,xyz=[v[ix] for v in (y,x,z,xyz)]
    ty,tx,tz,_=rays(c,cam)
    bg,bi=render(cam,*other[0]);bid=bi[y,x];mask=bid>=0
    oid=np.full(len(x),-1,int);oid[mask]=other[1][bid[mask]]
    decisions={};scores={};layers={};owner={};dd={}
    for key,(v,f) in tests.items():
        dist,face=render(cam,v,f);hit=dist[y,x]
        # Neighbours in A/B are fixed to 11. In C/D include all other
        # simultaneously selected edits. A target miss stays a target miss.
        dep=bg[y,x].copy();ids=oid.copy()
        for j,(n,pair) in enumerate(states[key].items()):
            d=render(cam,*pair)[0][y,x];a=d<dep;dep[a]=d[a];ids[a]=len(other[2])+j
        own=hit<dep;ids[own]=len(other[2])+len(states[key])
        d=np.minimum(dep,hit);q=classify(z,d)
        scores[key]=measures(abs(dist[ty,tx]-tz))
        layers[key]=q;owner[key]=ids;dd[key]=d
        decisions[key]={**count(q),'target_first':int(own.sum()),'all_valid':len(q)}
        for cat in (2,3,4):
            b=q==cat
            # Nearer model is the location of a penetration conflict. For farther
            # or missing geometry the evidence lives at the measured position.
            points=coords(cam,x[b],y[b],d[b]) if cat==2 else xyz[b]
            vox=np.unique(np.floor(points*4).astype('i'),axis=0)
            obs[key,cat].update(map(tuple,vox.tolist()))
    for key in tests:
        a=layers['A']!=4;b=layers[key]!=4
        decisions[key].update(first_changed=int((owner[key]!=owner['A']).sum()),lost=int((a&~b).sum()),retained=int((a&b).sum()),
            baseline_hits=int(a.sum()),new_hits=int((~a&b).sum()),new_conflicts=int(((layers['A']==1)&(layers[key]!=1)).sum()),
            corrected=int(((layers['A']!=1)&(layers[key]==1)).sum()))
    np.savez_compressed(output,xy=np.c_[x,y].astype('i'),observed_z=z,**layers,**{k+'_object':a for k,a in owner.items()},**{k+'_depth':a for k,a in dd.items()})
    return scores,decisions,len(tz),int((~(np.isfinite(z0)&(z0>0))).sum())
def one(s,k,cam,old,selected,ctrl,db,inv):
    out=O/domain/s/k;out.mkdir(parents=True,exist_ok=True)
    c=inv[k];frames=cam.rows(c);other_ids=sorted(set(selected)-{k})
    bg=context(db,old,set(selected)|{k})
    n0={i:combine(old[i]) for i in other_ids}
    n1={i:combine(selected[i]) for i in other_ids}
    U=np.load(Path('objects')/k/'samples.npz')['U']
    versions={'A':old[k],'C':selected.get(k,old[k])};notes={}
    for left,right in [('A','B'),('C','D')]:
        try:
            candidate,fit=checked(versions[left],U,branch)
            reloaded=save_parts(out/right,candidate)
            need(all(np.array_equal(candidate[n][1],reloaded[n][1]) and np.array_equal(versions[left][n][0][:,:2],reloaded[n][0][:,:2]) for n in reloaded),'topology drift')
            versions[right]=reloaded;notes[right]=fit
        except Exception as exc:notes[right]=dict(failed=repr(exc),action='no_update')
    tests={key:combine(v) for key,v in versions.items()}
    states={key:n0 if key in ('A','B') else n1 for key in tests}
    evidence=defaultdict(Counter);rows=[]
    for i,f in enumerate(frames):
        a,_=views.read(f)
        scores,scene,n,missing=frame_map(a,c,bg,tests,states,evidence,out/f'frame{i}.npz')
        rows.append(dict(name=f['raw'],role=f['role'],crop=f['crop'],scores=scores,context=scene,n=n,invalid_depth_crop=missing))
    scores=rg.collapse(rows)
    original=load(P2/'assessment'/s/(k+'.json'))['cameras']
    for role,data in scores.items():
        if data:
            need(data['A']==original[role]['review11'] and data['C']==original[role]['review13'],('reference mismatch',s,k,role))
    maps={};rec=[]
    for key in tests:
        agg=Counter()
        for row in rows:agg.update(row['context'][key])
        report={}
        for cat in (2,3,4):
            store=evidence[key,cat];report[cat]=clusters(store)
            maps[key+str(cat)]=np.asarray([(*cell,n) for cell,n in store.items()],dtype='i').reshape(-1,4)
        rec.append(dict(site=s,id=k,variant=key,protected=ctrl[k]['high_group']=='high',edited=k in selected,
           review=scores['review'].get(key),primary=scores['primary'].get(key),scene=dict(agg),spatial=report))
    np.savez_compressed(out/'votes.npz',**maps)
    save(out/'paired.json',dict(geometry=notes,frames=rows,summary=rec,context_objects=bg[2]+other_ids+[k],
        missing_id=-1,domain='valid MVS z in original roof buffer 2 m, z>base-3; independent of model',cell_m=.25,
        assumption='diagnostic 0.30 m; near/free, far/foreground, missed, unknown are separate. No inferred wall observations.',
        notes='All 4 variants diagnostic, full training-only refit; no CV credit, no acceptance change.'))
    return rec
def main(site):
    os.chdir(ROOT/'batch'/site)
    db=bundles('.');ctrl,old,_=scene11(site,db);inv=load('inventory.json')
    sel=load(P2/'assessment'/site/'state.json')['selected']
    new={}
    for k,r in sel.items():
        path=P2/r['artifact'];need(digest(path/'geometry.npz')==r['geometry_sha256'],'parent changed')
        new[k]=read_parts(path)
    cam=rg.Cameras();data=[]
    for k in list(sel)+(['B014','B006']if site=='plymouth' else ['B060']):
        path=O/domain/site/k/'paired.json'
        rec=load(path)['summary'] if path.exists() else one(site,k,cam,old,new,ctrl,db,inv)
        data+=rec;print(k,len(rec),[(v['variant'],v['scene']['match'],v['scene']['lost']) for v in rec],flush=True)
    save(O/domain/(site+'.json'),data)
if __name__=='__main__':main(sys.argv[1])
