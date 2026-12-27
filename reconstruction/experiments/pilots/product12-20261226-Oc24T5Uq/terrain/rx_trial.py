"""One-shot, isolated lowering experiment. Does not decide production eligibility."""
from sources import *
from sampler import Terrain
from clearscan import free
from edge_patch import OFF,around,near_entities
from add_border import materialized
from mesh import topology,verify
from exchange import read,put
from scipy.spatial import cKDTree
BASE=O/'final4h';D=O/'rx4i'
def classify(s):
    q=np.load(QA/'final_support'/(s+'_rx.npz'));z=np.load(QA/'paired/clear4h'/(s+'.npz'));idx=q['rows'];sc=q['scores'];flags=free(sc)
    match=(z['ground_minus_endpoint'][idx]>2)&flags[:,2]&(sc[:,0,0]>=3)
    if not match.any():return None
    t=Terrain(s,BASE/'out')
    assert load(P/'qa/clear4h'/s/'results.json')['mesh']==t.version
    cloud=np.load(QA/'final_support'/(s+'_rx_cloud.npz'));X=cloud['xyz'];N=cloud['normals']
    horizontal=abs(N[:,2])>=.75;upright=abs(N[:,2])<.45
    ix=idx[match];p=z['endpoint'][ix];rc=np.floor((p[:,:2]-t.origin)*2).astype(int)[:,::-1];H=t(p[:,:2]);rays=z['ray_id'][ix]
    rec=[]
    for j,u in enumerate(p):
        dist=np.linalg.norm(X[:,:2]-u[:2],axis=1);local=dist<.35
        low=local&(abs(X[:,2]-u[2])<=.25)
        high=local&(abs(X[:,2]-H[j])<=.25)
        wall=local&(X[:,2]>u[2]+.25)&(X[:,2]<H[j]-.25)
        r,c=rc[j]
        contacts=int((low&horizontal).sum());top=int((high&horizontal).sum())
        top_free=bool(flags[match][j,1])
        # Require both the receiver and the upper surface to be in independently voted free space.
        # If the upper surface is supported by more horizontal cloud points, do not move it.
        ok=top_free and contacts>=3 and contacts>top and t.group[r,c] not in (3,13) and t.mat[r,c]!=MAT.index('water')
        rec.append(dict(ray_id=int(rays[j]),rc=rc[j],endpoint=u,old_hit=z['hit'][ix[j]],above=H[j],endpoint_vote=sc[match][j,0],upper_vote=sc[match][j,1],
            receiver_vote=sc[match][j,2],first_strong=z['selected'][ix[j]],supporting_views=z['peer'][ix[j]],lower_horizontal=contacts,
            intermediate_vertical=int((wall&upright).sum()),upper_horizontal=top,source=EV[t.ev[r,c]],material=MAT[t.mat[r,c]],
            upper_free=top_free,trial=ok))
    return rec,t,X,N,rc,p,H
def go(s,b):
    rec,t,raw,norm,rc,p,H=b
    keys=np.array([q['trial']for q in rec]);sites=np.unique(rc[keys],axis=0)
    X=t.z.copy();changes={};share={}
    # Selected half-metre cells switch sides. Leave every associated load point and all neighbouring
    # upper and lower controls fixed. Existing two-level knots force reuse of the lower branch.
    for r,c in sites:
        q=keys&(rc[:,0]==r)&(rc[:,1]==c)
        for dy,dx in OFF:share.setdefault((r+dy,c+dx),[]).extend(p[q,2])
    for r,c in sites:
        for k,(dy,dx)in enumerate(OFF):
            arounds=around(r+dy,c+dx,t);levels=np.unique([t.z[at]for at in arounds])
            est=np.float32(np.median(share[(r+dy,c+dx)])+.025)
            if len(levels)==2:est=levels[0]
            X[r,c,k]=min(X[r,c,k],est)
    changed=(X!=t.z).any(-1)
    assert not np.any(changed&((t.group==3)|(t.group==13)|(t.mat==MAT.index('water'))))
    print(s,'rx',len(p),'upper+rx',keys.sum(),'selected cells',len(sites),'changed',changed.sum(),flush=True)
    ev=t.ev.copy();g=t.group.copy()
    ev[changed]=np.maximum(1,ev[changed]);g[changed]=16
    wet=t.mat==MAT.index('water');z=.5*(X[...,0]+X[...,2]);n=2*z.size
    v,f,m,e,gp,Z,e2=topology(z,wet,ev,t.mat,g,t.origin,materialized(X))
    assert np.array_equal(X,Z)and np.array_equal(e2,ev)
    checks=verify(v,f,t.bounds,n)
    for keys0,arr,name in [(EV,e,'evidence'),(MAT,m,'materials')]:checks[name]={k:int(n0)for k,n0 in zip(keys0,np.bincount(arr,minlength=len(keys0)))if n0}
    checks.update(riser_terrain=int((gp==10).sum()),riser_bank=int((gp==11).sum()),riser_extension=int((gp==13).sum()))
    old=read(BASE/'out'/s/'Terrain.npz',coded=True);meta=old['meta']
    meta['topology']=checks;meta['group_names']['16']='unaccepted_lower_shelf_trial'
    meta['rx_warning']='Once only. Observed cells may represent a true second layer. Excluded from 4h.'
    mesh=put(D/'out',s,'Terrain','terrain',v,f,np.asarray(MAT)[m],np.asarray(EV)[e],gp,meta=meta)
    h=sha(mesh)
    np.savez(D/'sample'/(s+'.npz'),bounds=t.bounds,corners=X,step=.5,m=t.mat,e=ev,g=g,materials=MAT,evidence=EV,terrain_sha=h)
    dump(D/'out'/s/'ready.json',dict(site=s,sha256=h,kind='terrain',objects=1,count=1,topology=checks,version='rx4i'))
    u=Terrain(s,D/'out');dz=u(p[:,:2])-p[:,2];d0=H-p[:,2]
    for j,m in enumerate(rec):m.update(after=dz[j]+p[j,2],gap_before=d0[j],gap_after=dz[j])
    supports=load(P/'objects/stage/qa'/(s+'_cars.json'))['cars']
    wheels=np.array([w[:2]for x in supports.values()for w in x['contacts']]).reshape(-1,2)
    assert np.array_equal(t(wheels),u(wheels))
    # Before/after both sheets at all horizontal point samples within moved cells.
    cols=np.floor((raw[:,:2]-t.origin)*2).astype(int)
    active=changed[cols[:,1],cols[:,0]]&(np.abs(norm[:,2])>=.75)
    zold=t(raw[active,:2]);znew=u(raw[active,:2]);depth=raw[active,2]
    d0m=abs(zold-depth);d1m=abs(znew-depth)
    box=near_entities(s,t,changed,'r04')
    result=dict(site=s,base=t.version,sha=h,protocol='joint_rx_once',observations=rec,entities=box,unchanged_wheels=len(wheels),
        counts=dict(rx=len(p),high_confidence=keys.sum(),cells=len(sites),changed_cells=changed.sum(),changed_original_observed=(changed&(t.ev==0)).sum(),
                    held_high_after=(dz>2).sum(),strong_high_after=(keys&(dz>2)).sum(),beyond_25cm=(keys&(dz>.25)).sum(),
                    maximum_gap_after_selected=dz[keys].max(),horizontal_points=len(depth),
                    close_25cm_before=(d0m<=.25).sum(),close_25cm_after=(d1m<=.25).sum(),lost_prior_25cm=((d0m<=.25)&(d1m>.25)).sum(),
                    above2m_before=(d0m>2.).sum(),above2m_after=(d1m>2.).sum(),gained_high=((d0m>2.)&(d1m<=2.)).sum(),new_high=((d0m<=2.)&(d1m>2.)).sum()))
    dump(D/'qa'/(s+'.json'),result)
    print('result',result['counts'],box,flush=True)
if __name__=='__main__':
    for n in ['qa','out','sample']:(D/n).mkdir(exist_ok=True,parents=True)
    for s in os.environ['SITES'].split():
        b=classify(s)
        if b is not None:go(s,b)
