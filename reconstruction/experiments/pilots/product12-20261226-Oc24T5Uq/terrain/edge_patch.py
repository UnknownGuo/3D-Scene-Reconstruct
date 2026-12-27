"""Single alternate at confirmed low channel margins. Never changes locked border4g."""
from sources import *
from sampler import Terrain
from mesh import topology,verify
from add_border import materialized
from exchange import read,put
from constraints import returned
from collections import defaultdict
import sys
D=O/'step4h'; BASE=O/'border4g'
OFF=np.array([(0,0),(0,1),(1,1),(1,0)])
def around(row,col,t):
    return [(int(row-dy),int(col-dx),k)for k,(dy,dx)in enumerate(OFF) if 0<=row-dy<t.shape[0] and 0<=col-dx<t.shape[1]]
def select(s):
    t=Terrain(s,BASE/'out')
    d=np.load(QA/'paired/clear4g'/(s+'.npz'));p=np.load(BASE/'qa'/(s+'_probe.npz'));i=p['rows']
    assert str(p['source_hash'])==sha(QA/'paired/clear4g'/(s+'.npz'))
    scores=p['scores'];peer=d['peer'][i];xy=d['endpoint'][i];cl=d['flag'][i];jump=d['ground_minus_endpoint'][i];near=d['water_distance'][i]
    actual=(scores[:,1,0]>=3)&(peer>=2)
    eligible=(cl>=4)&(abs(d['dense_layer'][i]-xy[:,2])<=.48)&(jump>.30)&(jump<=3.5)&(near>5.)&actual&p['strong_map'][:,-1]
    # Border-only occupancy risk. No raw layer exists outside the original domain.
    # A second directional view and a stable observed endpoint are required.
    extension=(~d['original_hit'][i])&(~d['original_end'][i])&(peer>=1)&(scores[:,1,0]>=3)&(near>5.)&d['strong'][i]
    return t,d,p,i,eligible,extension
def near_entities(s,t,change,folder):
    f=P/'outputs'/folder/'stage1'/s/'rt/manifest.json';q=load(f)['entities']
    ids=[k for k in q if k!='Terrain']
    boxes=np.array([q[k]['bbox_m']for k in ids]);dist=np.full(len(ids),np.inf)
    for y,x in np.argwhere(change):
        xy=t.origin+np.array([x,y])*t.step
        gap=np.maximum(0,np.maximum(xy-boxes[:,1,:2],boxes[:,0,:2]-xy-t.step))
        dist=np.minimum(dist,np.linalg.norm(gap,axis=1))
    return dict(assembly=folder,sha=sha(f),entities=len(ids),within_1m={ids[k]:dict(kind=q[ids[k]]['kind'],distance_m=dist[k])for k in np.flatnonzero(dist<=1+1.e-7)},nearest_m=float(dist.min()))
def build(s):
    t,d,p,idx,inland,ext=select(s)
    print(s,'interior',inland.sum(),'edge',ext.sum(),flush=True)
    if not (inland|ext).any():return dict(base=t.version,eligible=0)
    lower=defaultdict(list);source=defaultdict(set);adopted=set()
    valid=(t.ev!=0)&(t.group!=3)&(t.mat!=MAT.index('water'))
    def cell(xy):return tuple(np.floor((xy[:2]-t.origin)/t.step).astype(int)[::-1])
    def validrc(r,c):return 0<=r<t.shape[0] and 0<=c<t.shape[1]
    # Reassign the lower shelf at a corner without lowering the adjacent surveyed upper branch.
    # Admit only ground with at least three coherent, backing dense returns in a 3x3 neighbourhood.
    if inland.any():
        raw=returned(s,scene(s),{});initial=Terrain(s)
        for j in idx[inland]:
            end=d['endpoint'][j];r,c=cell(end)
            if not valid[r,c] or t.group[r,c]==13:continue
            v,w=np.floor((end[:2]-initial.origin)/.5).astype(int)[::-1]
            neigh=raw[max(v-1,0):v+2,max(w-1,0):w+2]
            if (abs(neigh-end[2])<=.48).sum()<3:continue
            lower[r,c].append(float(end[2]+.025));source[r,c].add(int(d['ray_id'][j]));adopted.add(int(j))
    # Measure at <=0.05 m along the observed approach. The beam itself is an
    # upper bound, never a surface observation. Its last in-domain segment is kept.
    for j in idx[ext]:
        x=d['hit'][j];y=d['endpoint'][j];n=int(np.ceil(np.linalg.norm(x-y)/.05))
        for b in np.linspace(x,y,n+1):
            r,c=cell(b)
            if not validrc(r,c) or t.group[r,c]!=13 or not valid[r,c]:continue
            level=max(b[2]-.025,y[2]+.025)
            if np.max(t.z[r,c])-level>3.5:continue
            lower[r,c].append(float(level));source[r,c].add(int(d['ray_id'][j]));adopted.add(int(j))
    X=t.z.copy();nodes=defaultdict(list);limits={cell:min(v)for cell,v in lower.items()}
    for (r,c),v in limits.items():
        for k,(dy,dx)in enumerate(OFF):nodes[r+dy,c+dx].append(((r,c,k),v))
    for (r,c),target in nodes.items():
        incid=around(r,c,t);chosen=[q[0]for q in target];bound=np.float32(min(q[1]for q in target))
        assert all(valid[k[:2]]for k in chosen)
        heights=np.array([t.z[k]for k in incid]);lo,hi=heights.min(),heights.max()
        if hi<=bound:continue
        outside=all(t.group[k[:2]]==13 for k in chosen)
        assert outside or all(t.group[k[:2]]!=13 for k in chosen)
        allowed=lambda k:valid[k[:2]] and (t.group[k[:2]]==13)==outside
        # If two duplicate levels exist only the lower can be shared. A protected
        # low height may bound progress. Never introduce a third supporting height.
        if hi>lo:
            L=[k for k in incid if t.z[k]==lo]
            if not all(map(allowed,L)):bound=max(lo,bound)
            else:bound=min(lo,bound)
            to_lower=set(chosen+L)
        else:
            L=[k for k in incid if allowed(k)]
            to_lower=set(chosen+L)
        for k in to_lower:
            if allowed(k):X[k]=min(t.z[k],bound)
    change=(t.z!=X).any(-1);assert not np.any(change&~valid) and np.all(X<=t.z)
    orig=Terrain(s,O/'v4g/out')
    if not inland.any():
        b,a=np.rint((orig.origin-t.origin)[::-1]*2).astype(int)
        assert not change[b:b+orig.shape[0],a:a+orig.shape[1]].any()
    boxes=[near_entities(s,t,change,r) for r in ['v3','r04']]
    print(s,'changed',change.sum(),'direct',np.sum(change&(t.ev==0)),boxes[-1],flush=True)
    g=t.group.copy();ev=t.ev.copy();g[change&(g!=13)]=15
    wet=t.mat==MAT.index('water');H,W=t.shape;ntop=2*H*W
    z=.5*(X[...,0]+X[...,2]);v,f,m,e,gp,C,e2=topology(z,wet,ev,t.mat,g,t.origin,materialized(X))
    assert np.array_equal(X,C)and np.array_equal(ev,e2)
    border=(g==13);assert np.all(e2[border]==2)
    if border.any():
        mid=v[f[ntop:],:2].mean(1);bounds=np.asarray(orig.bounds)
        outer=((mid<=bounds[:2])|(mid>=bounds[2:])).any(1)
        gp[ntop:][outer]=13
        assert (e[ntop:][outer]==2).all()
    checks=verify(v,f,t.bounds,ntop)
    for keys,arr,name in [(EV,e,'evidence'),(MAT,m,'materials')]:checks[name]={k:int(n0)for k,n0 in zip(keys,np.bincount(arr,minlength=len(keys)))if n0}
    checks.update(riser_terrain=int((gp==10).sum()),riser_bank=int((gp==11).sum()),riser_extension=int((gp[ntop:]==13).sum()))
    old=read(BASE/'out'/s/'Terrain.npz',coded=True)
    assert np.array_equal(old['mat'][:ntop],m[:ntop]) and np.array_equal(old['evidence'][:ntop],e[:ntop])
    report=dict(site=s,base=t.version,rows_eligible=int(inland.sum()+ext.sum()),interior=int(inland.sum()),extended=int(ext.sum()),ids=sorted(int(d['ray_id'][i])for i in adopted),changed=int(change.sum()),
        footprint_m2=change.sum()*.25,changed_on_original=int((change&~border).sum()),changed_on_extension=int((change&border).sum()),
        direct=0,water=0,vehicle_pads=0,entities=boxes,max_drop_m=(t.z-X).max(),faces_delta=len(f)-len(old['f']),bounds=t.bounds,
        cells=[dict(rc=[y,x],xy=t.origin+np.array([x,y])*t.step,prior=t.z[y,x],now=X[y,x],rays=sorted(source[y,x]))for y,x in np.argwhere(change)])
    meta=old['meta'];meta['topology']=checks;meta['group_names']['15']='estimated_lower_shelf'
    meta['experimental_surface']=dict(base=t.version,patch='step4h',changes=int(change.sum()),original_ids=report['ids'],observations_unchanged=True)
    mesh=put(D/'out',s,'Terrain','terrain',v,f,np.asarray(MAT)[m],np.asarray(EV)[e],gp,meta=meta)
    h=sha(mesh)
    np.savez(D/'sample'/(s+'.npz'),bounds=t.bounds,corners=X,step=.5,m=t.mat,e=e2,g=g,materials=MAT,evidence=EV,terrain_sha=h)
    dump(D/'out'/s/'ready.json',dict(site=s,sha256=h,kind='terrain',objects=1,count=1,topology=checks,version='step4h'))
    u=Terrain(s,D/'out');ids=np.asarray(sorted(adopted),int);end=d['endpoint'][ids]
    report['targets']=[dict(ray=int(d['ray_id'][k]),endpoint=end[j],before=z0,after=z1)for j,(k,z0,z1)in enumerate(zip(ids,t(end[:,:2]),u(end[:,:2]))) if np.isfinite(z1)]
    report['sha256']=h;report['checks']=checks
    dump(D/'qa'/(s+'.json'),report)
    print(s,h,checks['faces'],flush=True)
    return report
if __name__=='__main__':
    for f in ['out','sample','qa']:(D/f).mkdir(parents=True,exist_ok=True)
    for s in sys.argv[1:] or os.environ['SITES'].split():build(s)
