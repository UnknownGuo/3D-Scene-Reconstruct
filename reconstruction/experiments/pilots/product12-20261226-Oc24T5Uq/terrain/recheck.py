"""Re-score changed dry centres with the original depth code. Same class masks and all pre-edit rows."""
from refine import *
from clearscan import acquire,task
from observations import depth
from core import location
from watercheck import quant
def evaluate(site,f):
    final=os.environ.get('TERRAIN_FINAL')=='final4h'
    where=QA/'final_support' if final else Q;where.mkdir(exist_ok=True)
    t=Terrain(site);u=Terrain(site,O/'final4h/out' if final else OUT)
    if final:
        x,y=np.rint((t.origin-u.origin)/u.step).astype('i')
        u.z=u.z[y:y+t.shape[0],x:x+t.shape[1]]
        assert t.z.shape==u.z.shape
    old=np.load(QA/'clear'/(site+'.npz'));assert str(old['terrain'])==t.version
    base0=old['scan'];h0=.5*(t.z[...,0].astype(float)+t.z[...,2]);h1=.5*(u.z[...,0].astype(float)+u.z[...,2])
    src=load(P/'qa/observations'/(site+'.json'))
    assert src['modeling_only']
    roster=P/'buildings/obs'/site/'cameras.json';assert sha(roster)==src['cameras_sha']
    frames=load(roster);assert all(c['role']=='modeling'for c in frames)
    center=location(site) if src['adapter']=='area_model' else np.zeros(3)
    # Include every changed and every original constrained or out-of-range centre.
    mask=h0!=h1
    if src['adapter']=='area_model':
        oldpts=np.load(QA/'air_rows.npz');b=oldpts['v3_bin']
        use=(b<0)|(b>=9)|np.isfinite(oldpts['cap'])
        mask[oldpts['r'][use],oldpts['c'][use]]=True
    r,c=np.where(mask);xy=t.origin+np.c_[c,r]*.5+.25
    p0=np.c_[xy,h0[mask]]+center
    p1=np.c_[xy,h1[mask]]+center
    x,o,v=task(np.vstack([p0,p1])-[0,0,3.],7)
    xyz0=x.astype(float);xyz1=xyz0+[0.,0.,3.]
    start=time.monotonic();used=0
    for j,cam in enumerate(frames):
        C=np.asarray(cam['C'])+center;R=np.array(cam['R']);K=np.array(cam['K'])
        H,W=cam['shape'];p=np.r_[R.ravel(),C,K[0,0],K[1,1],K[0,2],K[1,2]].astype('f8')
        def frustum(xyz):
            p=(xyz-C)@(K@R).T;u,w,d=p.T
            return np.stack([u,w,d,W*d-u,H*d-w],axis=-1)
        if not (np.maximum(frustum(xyz0),frustum(xyz1))>=-.01).all(axis=1).any():continue
        dep=depth(cam);used+=1
        f(len(x),x.ctypes.data,o.ctypes.data,p.ctypes.data,W,H,dep.ctypes.data,v.ctypes.data)
        if (j+1)%250==0:print(site,j+1,used,round(time.monotonic()-start,1),flush=True)
    N=len(r);pre=v[:N];post=v[N:]
    assert np.array_equal(base0[mask],pre),(site,np.count_nonzero(base0[mask]!=pre))
    hprev=free(base0[...,6,:]);postgrid=base0.copy();postgrid[mask]=post;hpost=free(postgrid[...,6,:])
    def metric(q):
        both=q&hprev&hpost;gained=q&hprev&~hpost
        class1=q&(postgrid[...,6,0]>=3)
        blank=q&(postgrid[...,6,:2].sum(-1)==0)
        return dict(n=int(q.sum()),prior_free=int((q&hprev).sum()),remaining=int((q&hpost).sum()),
            both=int(both.sum()),new=int((q&~hprev&hpost).sum()),no_longer_flagged=int(gained.sum()),
            no_longer_flagged_now_surface3=int((gained&class1).sum()),no_longer_flagged_now_unresolved=int((gained&blank).sum()),
            near3=int(class1.sum()),no_positive_evidence=int(blank.sum()),
            near_below_2m_conflict=int((q&hpost&(postgrid[...,:2,0].max(-1)>=3)).sum()))
    wet=t.mat==zone;estimated=(t.ev!=0)&~wet
    q={'all':np.ones_like(wet),'dry_estimated':estimated,'dry_measured':(~wet)&~estimated,'wet':wet,
        'changed':h0!=h1,'centres_dropped_2m':(h0-h1)>2}
    if src['adapter']=='area_model':
        for k,active in {'constrained':np.isfinite(oldpts['cap']),'initial_93':oldpts['v2_above'],'initial_3':oldpts['v3_above'],'lower_36':b<0,'upper_180':b>=9,'orig_327517':b==b}.items():
            m=np.zeros_like(wet);m[oldpts['r'][active],oldpts['c'][active]]=True;q[k]=m
    results={k:metric(flag)for k,flag in q.items()}
    np.savez_compressed(where/(site+'_recheck.npz'),r=r,c=c,before=pre,after=post,z0=h0[mask],z1=h1[mask],sha_before=t.version,sha_after=u.version)
    report=dict(site=site,sha_before=t.version,sha_after=u.version,scored=len(r),checked_cameras=used,registered=len(frames),old_score_mismatches=0,metrics=results)
    dump(where/(site+'_recheck.json'),report)
    print(site,'checked',used,len(r),results['dry_estimated'],flush=True)
if __name__=='__main__':
    f=acquire()
    for s in sys.argv[1:]:evaluate(s,f)
