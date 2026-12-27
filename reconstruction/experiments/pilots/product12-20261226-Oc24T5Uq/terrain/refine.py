"""Constrained V4 branch. Keep deployed V3 in place. Never use water/vehicle voids for excavation."""
from mesh import corners,topology,verify,fan
from solve import X3
from sources import *
from sampler import Terrain
from exchange import read,put
from clearscan import free
import sys,time
D=O/os.environ.get('REFINEMENT_FOLDER','v4safe')
assert D.parent==O and D.name.startswith('v4')
BEFORE=O/os.environ['INPUT_FOLDER'] if os.environ.get('INPUT_FOLDER') else O
assert BEFORE==O or (BEFORE.parent==O and BEFORE.name.startswith('v4'))
SAFE=os.environ.get('GUARDED','0')=='1'
ROUND=os.environ.get('INPUT_RAYS','clear1');assert ROUND.startswith('clear') and Path(ROUND).name==ROUND
Q=D/'qa';OUT=D/'out'
for p in [Q,OUT,D/'sample']:p.mkdir(exist_ok=True,parents=True)
zone=MAT.index('water')
def center_support(a,t,site,md):
    upper=QA/'clear'/(site+'.npz');grid=np.load(bind(md,upper))
    assert str(grid['terrain'])==load(O/'out'/site/'ready.json')['sha256']
    h=.5*(t.z[...,0]+t.z[...,2])
    s=grid['scan'];assert np.array_equal(grid['delta'],np.arange(7)*.5-3)
    if BEFORE!=O:
        change=np.load(bind(md,BEFORE/'qa'/(site+'_recheck.npz')))
        assert str(change['sha_after'])==t.version
        s[change['r'],change['c']]=change['after']
    sl=free(s[...,6,:])&(t.ev!=0)&(t.mat!=zone)
    iy,ix=np.where(sl);e=s[iy,ix].astype('i')
    low=e[:,:6,0];k=low.argmax(axis=1)
    span=np.maximum(3,e[:,6,0]*1.5+1);good=(low.max(1)>=span)
    # Fit a weighted lower-support peak over the near-surface plateau, using only tested depths.
    delta=np.asarray(grid['delta']);mass=(np.abs(np.arange(7)[None,:]-k[:,None])<=1)*e[:,:,0]
    dz=(mass*delta).sum(1)/np.maximum(1,mass.sum(1))
    goal=np.full(t.shape,np.inf,'f')
    goal[iy[good],ix[good]]=h[iy[good],ix[good]]+dz[good]
    # Keep only spatially consistent neighbourhoods, never a spike unsupported by neighbouring cells.
    adjacent=nd.convolve(np.isfinite(goal).astype('u1'),np.ones((3,3),'u1'),mode='constant')
    goal[(adjacent<2)]=np.inf
    proof=None
    if SAFE:
        from constraints import assess
        proof=assess(site,a,t,md,goal,s)
        goal=proof['aim']
    return goal,sl,proof
def spans(x,y,origin,shape):
    """Rasterize the entire in-domain segment, including each SW-NE and horizontal/vertical cut."""
    x=x.copy();y=y.copy();x[:2]=(x[:2]-origin)*2;y[:2]=(y[:2]-origin)*2
    d=y-x;knots=[0.,1.]
    for a,b in [(x[0],d[0]),(x[1],d[1]),(x[0]-x[1],d[0]-d[1])]:
        if abs(b)<1e-10:continue
        lo,hi=sorted([a,a+b]);knots.extend((k-a)/b for k in range(int(np.floor(lo))+1,int(np.ceil(hi))))
    knots.sort();H,W=shape
    for j,i in zip(knots[:-1],knots[1:]):
        if i-j<1e-10:continue
        p=x+(.5*(i+j))*d;c=int(np.floor(p[0]));r=int(np.floor(p[1]))
        if 0<=r<H and 0<=c<W:
            yield r,c,x+d*j,x+d*i
def height(z,r,c,p):
    a,b=p[0]-c,p[1]-r
    return z[0]*(1-max(a,b))+z[2]*min(a,b)+z[1]*max(a-b,0.)+z[3]*max(b-a,0.)
def segments(a,t,site,md):
    root=P/'qa'/ROUND/site
    eq=np.load(bind(md,root/'support_exact.npz'));p=np.load(bind(md,root/'hits.npz'))
    z=load(bind(md,root/'results.json'));assert z['mesh']==t.version
    cfg=P/'work/lines'/site
    info=load(bind(md,cfg/'rays.json',z['observations']))
    rays=np.memmap(bind(md,cfg/'rays.bin',info['rays_sha']),mode='r',dtype=np.dtype([tuple(x[:2])+((x[2],)if len(x)>2 else ())for x in info['dtype']]))
    C=np.load(bind(md,cfg/'support.npz',info['support']))['camera']
    sel=(eq['strong']|eq['asset'])&(eq['ev']!=0)&(eq['mat']!=zone)
    # On a second pass retain the three kinds of evidence separately. A direct
    # sector already participating in a registered asset conflict may be clipped,
    # pending reclassification to estimated. It never enters the initial denominator.
    if SAFE or BEFORE!=O:sel|=eq['asset']&(eq['mat']!=zone)
    assert np.array_equal(eq['strong'],free(eq['score']))
    assert np.array_equal(p['location'],eq['xyz']) and np.array_equal(p['endpoint'],eq['endpoint'])
    X=eq['xyz'][sel].astype(float);Y=eq['endpoint'][sel].astype(float)
    rows=rays[p['index'][sel]];assert np.array_equal(Y,rows['pos'])
    E=C[rows['camera']];direction=Y-E
    direction/=np.linalg.norm(direction,axis=1)[:,None]
    # Start one raster-width before the hit so the first high side of a step is included.
    start=X-.5*direction
    tail=Y-rows['margin'][:,None]*direction
    asset=eq['asset'][sel];target=eq['target'][sel];confirm=eq['confirmed'][sel]
    valid_end=t.query(Y[:,:2]);Z=valid_end['z']
    peer=None
    if SAFE:
        paired=np.load(bind(md,P/'qa/paired04'/(site+'.npz')))
        k=np.searchsorted(paired['ray_index'],p['index'][sel]);assert np.array_equal(paired['ray_index'][k],p['index'][sel])
        peer=paired['other'][k];confirm=confirm|(peer[:,3]>=2)
    reason=np.zeros(len(X),'u1');hmin=t.z.min();hmax=t.z.max()
    for id,mask in [(1,~np.isfinite(Z)),(2,(Y[:,2]<hmin-.5)|(Y[:,2]>hmax+2.)),(3,(Z-Y[:,2]>3.)|(X[:,2]-Y[:,2]>3.)),(4,valid_end['mat']=='water'),(5,(target[:,0]<3)&~confirm&~asset)]:
        reason[mask&(reason==0)]=id
    if SAFE:reason[(peer[:,3]==0)&~asset&(reason==0)]=7
    goal=np.full(t.shape,np.inf,'f');where_asset=np.zeros(t.shape,bool);n=np.zeros(t.shape,'i')
    evidence=np.zeros(t.shape,'u1');ixy=[];raw=[]
    for j in np.flatnonzero(reason==0):
        count=0
        for r,c,u,v in spans(start[j],tail[j],t.origin,t.shape):
            q=t.z[r,c]
            s=max(height(q,r,c,u)-u[2],height(q,r,c,v)-v[2])
            if s<-.02:continue
            floor=min(u[2],v[2])-.025
            if t.mat[r,c]==zone or t.group[r,c]==3:continue
            # The upright face may be an inferred riser lying on an observed landing.
            # Never excavate the supported landing from a lone back-target.
            if t.ev[r,c]==0 and not asset[j]:continue
            goal[r,c]=min(goal[r,c],floor);n[r,c]+=1
            evidence[r,c]|=int(confirm[j])|2*int(asset[j])
            where_asset[r,c]|=asset[j]
            ixy.append((j,r,c));raw.append((s,floor));count+=1
        if count==0:reason[j]=6
    # A single isolated uncertain ray is kept for review, never drilled into a hole.
    near=nd.convolve((n>0).astype('i'),X3.astype('i'),mode='constant')
    single=(n==1)&(near<2)&(evidence==0)
    goal[single]=np.inf
    flags={0:'path_available',1:'outside_endpoint',2:'outside_height_range',3:'deeper_than_scanned_support',4:'wet_target',5:'insufficient_target_support',6:'protected_surface',7:'no_directional_peer'}
    ids=np.flatnonzero(sel)
    np.savez_compressed(Q/(site+'_rays.npz'),active=ids,xyz=X,endpoint=Y,start=start,tail=tail,asset=asset,reason=reason,index=np.asarray(ixy,dtype='i').reshape(-1,3),upper=np.asarray(raw).reshape(-1,2))
    notes=dict(required=int((eq['ev'][sel]!=0).sum()),direct_asset_extra=int((eq['ev'][sel]==0).sum()),asset=int(asset.sum()),disposition={v:int((reason==k).sum())for k,v in flags.items()},isolated_cells=int(single.sum()),ray_ceiling_cells=int(np.isfinite(goal).sum()))
    return goal,where_asset,notes
def rawcorners(site,src,t):
    q=np.load(BEFORE/'qa'/(site+'.npz'))
    z,w,e,m,g=[q[k]for k in ('z','water','evidence','mat','group')]
    # Recover the actual vertex levels and fan from the source serialization. Center
    # evidence may have been downgraded after initial geometry and must not be refit.
    H,W=t.shape
    lo=src['v'][:(H+1)*(W+1),2].astype('f').reshape(H+1,W+1)
    hi=lo.copy();bits=np.zeros(lo.shape+(4,),bool)
    ix=src['f'][:2*H*W:2].reshape(H,W,3)
    for k,(a,b)in enumerate([(0,0),(0,1),(1,1),(1,0)]):
        q0=np.s_[a:H+a,b:W+b];v=t.z[...,k]
        hi[q0]=np.maximum(hi[q0],v)
        bits[q0][...,(k+2)%4]=(v>lo[q0])
    assert np.sum(hi>lo)+lo.size==len(src['v'])
    return z,w,e,m,g,lo,hi,bits
def resolve(a,t,z,w,e,m,g,lo,hi,bits,peaks,ray,asset,proof=None):
    h=.5*(t.z[...,0]+t.z[...,2]);M=np.minimum(peaks,ray)
    permitted=(e!=0)|asset
    # A confirmed near-surface layer can be vertically below an interpolated shore.
    # Keep the water and the supported vehicle pads fixed.
    closed=(w>0)|(g==3)
    lock=closed|nd.binary_dilation(w>0,X3)
    if BEFORE!=O:
        # A dry bank cell can be lowered on its high side. A shared wet corner
        # always retains its physical water level, including mixed-sector corners.
        lock=closed
        shoreline=nd.maximum_filter(np.where(w>0,h,-np.inf),3)
        M=np.maximum(M,shoreline+.015)
    if SAFE:
        # Genuine lower layers can contradict legacy direct tags. Direct present-day
        # high points and wet returns are not erased to accommodate a farther endpoint.
        lock=closed
        permitted=(~proof['keep'])|asset
        lim=proof['floor'].copy()
        # A support-certified transverse beam can be lower than the cell centre,
        # particularly at a retained grade break. Permit this only inside the
        # traversed cell, respecting the dry bank and original surface guards.
        allow=np.isfinite(ray)&permitted
        lim[allow]=np.maximum(np.minimum(h,proof['shore'])[allow],h[allow]-3.)
        lim[asset]=-np.inf
        M=np.maximum(M,lim)
    local=SAFE and 'local' in proof
    if local:
        lim=proof['local_floor']
        M=np.maximum(np.minimum(peaks,ray),lim)
    active=(M<t.z.max(2)+.025)&~lock&permitted
    if SAFE:active&=(M<h-.01)|asset
    top=np.where(active,M,np.inf)
    for _ in range(0 if local else 4):
        # bounded extension into unsupported missing neighbours
        halo=nd.minimum_filter(top,3)+.45
        if BEFORE!=O:halo=np.maximum(halo,shoreline+.015)
        if SAFE:halo=np.maximum(halo,proof['floor'])
        top=np.where(~lock&(e!=0)&(halo<h-.03),np.minimum(top,halo),top)
    changed=np.isfinite(top)
    z=z.copy();e=e.copy();g=g.copy()
    z[changed]=np.minimum(z[changed],top[changed])
    e[changed]=np.where((e[changed]==2)|~np.isfinite(peaks[changed]),2,1)
    g[changed]=8;g[active]=9;g[asset&active]=12
    if local:
        g[changed]=14
        e[changed]=np.where(proof['target'][changed],1,2)
    r,c=np.where(nd.maximum_filter(np.pad(changed,((0,1),(0,1))),size=2,origin=0,mode='constant'))
    dy=np.array([-1,-1,0,0]);dx=np.array([-1,0,0,-1])
    y=np.clip(r[:,None]+dy,0,h.shape[0]-1);x=np.clip(c[:,None]+dx,0,h.shape[1]-1)
    b=bits[r,c];v=np.where(b,hi[r,c,None],lo[r,c,None])
    # Connected binary vertex fans. Each output sector height is upper-bounded by
    # every participating original height. A direct height may move by at most
    # 8 cm, except where the separately measured wall/tyre itself intervenes.
    limit=top[y,x];bound=np.minimum(v,limit)
    rigid=closed[y,x]
    original_direct=(t.ev[y,x]==0)&~asset[y,x]
    if SAFE:
        original_direct=proof['keep'][y,x]&~asset[y,x]
        limit_floor=np.minimum(v,lim[y,x])
        # Unaffected neighbouring returns are kept within the original 8 cm guard.
        tight=np.where(original_direct,v-.08,limit_floor-.08)
        tight=np.where(rigid,v,tight)
        # A beam on one edge may clip the higher corner without forcing a new measured centre.
        tight=np.where(asset[y,x],np.minimum(proof['shore'][y,x],v),tight)
    weight=np.where(rigid,100.,np.where(original_direct,25.,np.where(np.isfinite(limit),8.,1.)))
    best=np.sum((v-bound)**2*weight,axis=1)*1.e7+1.e-10
    bestlo=lo[r,c].copy();besthi=hi[r,c].copy();bestbits=b.copy()
    for code in [0,1,2,3,4,6,7,8,9,11,12,13,14]:
        upper=(code&(1<<np.arange(4)))>0
        bottom=bound[:,~upper].min(1)
        high=bound[:,upper].min(1) if code else bottom
        if local:
            # On a three-level mixed corner let the neighbouring lower shelf
            # anchor the transition. A feasible partial descent is preferable
            # to holding a disproved high corner or lowering an adjacent survey.
            bottom=np.maximum(bottom,tight[:,~upper].max(1))
            high=np.maximum(high,tight[:,upper].max(1)) if code else bottom
        result=np.where(upper,high[:,None],bottom[:,None])
        delta=v-result
        valid=(~((delta>.000001)&rigid).any(1))&(~((delta>.08)&original_direct).any(1))
        if SAFE:valid&=(result>=tight-1.e-6).all(1)
        if local:valid&=(result<=v+1.e-7).all(1)
        if code:valid&=high>bottom+.012
        loss=np.sum((result-bound)**2*weight,axis=1)+(.001 if code else 0.)
        good=(loss<best)&valid
        bestlo[good]=bottom[good];besthi[good]=high[good];bestbits[good]=upper
        best[good]=loss[good]
    lo[r,c]=bestlo;hi[r,c]=besthi;bits[r,c]=bestbits
    # On a shared edge the two sector orders cannot cross. Restore only affected
    # corner fans, monotonically returning toward the previously valid topology.
    inverse=np.full(lo.shape,-1,'i');inverse[r,c]=np.arange(len(r))
    fixes=0
    for _ in range(50):
        H,W=h.shape
        def sector(k,dr,dc):
            v0=np.s_[dr:H+dr,dc:W+dc]
            return np.where(bits[v0][...,k],hi[v0],lo[v0])
        sw=sector(2,0,0);se=sector(3,0,1);ne=sector(0,1,1);nw=sector(1,1,0)
        p=(se[:,:-1]-sw[:,1:])*(ne[:,:-1]-nw[:,1:])<0
        q=(nw[:-1]-sw[1:])*(ne[:-1]-se[1:])<0
        if not p.any() and not q.any():break
        for rows,cols,u,vv in [(*np.where(p),0,1),(*np.where(q),1,0)]:
            rows+=u;cols+=vv;rows1=rows+vv;cols1=cols+u
            # Prefer collapsing one unprotected step to its lower end, keeping
            # the high side of the other endpoint (and therefore the required clearance).
            pair=np.stack([inverse[rows,cols],inverse[rows1,cols1]],axis=-1)
            if not len(pair):continue
            rr=r[pair];cc=c[pair];move=v[pair]-lo[rr,cc,None]
            loss=np.sum(move**2*weight[pair],axis=-1)
            locked=(pair<0)|((move>1.e-6)&rigid[pair]).any(-1)|((move>.08)&original_direct[pair]).any(-1)
            if SAFE:locked|=(lo[rr,cc,None]<tight[pair]-1.e-6).any(-1)
            loss[locked]=np.inf
            restore=locked.all(1)
            merge=pair[np.arange(len(pair)),loss.argmin(1)][~restore]
            hi[r[merge],c[merge]]=lo[r[merge],c[merge]];bits[r[merge],c[merge]]=False
            for addr in pair[restore].T:
                kk=addr[addr>=0];fr=r[kk];fc=c[kk]
                lo[fr,fc]=v[kk].min(1);hi[fr,fc]=v[kk].max(1);bits[fr,fc]=b[kk]
                fixes+=len(kk)
    if fixes:print('fans restored at crossings',fixes,flush=True)
    return z,w,e,m,g,(lo,hi,bits),top
def process(site):
    start=time.monotonic();meta={};t=Terrain(site,BEFORE/'out');a=scene(site)
    path=bind(meta,BEFORE/'out'/site/'Terrain.npz',t.version)
    src=read(path,coded=True)
    x0=rawcorners(site,src,t)
    peak,hard,proof=center_support(a,t,site,meta);beam,asset,stats=segments(a,t,site,meta)
    print(site,'centres',hard.sum(),np.isfinite(peak).sum(),stats,flush=True)
    if os.environ.get('FOCUSED')=='1':
        from patch_endpoints import pressure
        peak,beam,asset,proof,low=pressure(site,a,t,peak,beam,proof,Q,meta)
        stats['focus']=low
    z,w,e,m,g,sector,top=resolve(a,t,*x0,peak,beam,asset,proof)
    v,f,mat,ev,gp,X,e2=topology(z,w,e,m,g,a.xy,precomputed=sector)
    moved=np.max(abs(X-t.z),axis=2)>.0001
    assert (X-t.z).max()<1.e-5
    assert np.array_equal(X[w>0],t.z[w>0]) and np.array_equal(X[t.group==3],t.z[t.group==3])
    if SAFE:
        before=.5*(t.z[...,0]+t.z[...,2]);after=.5*(X[...,0]+X[...,2]);drop=before-after
        measured=proof['keep']&~asset
        stats.update(peer_floor_replaced=int((proof['mismatch']&(drop>.1)).sum()),
            measured_drop_max=float(drop[measured].max(initial=0)),near_bank_drop1m=int(((proof['shore']>-np.inf)&(drop>1.)).sum()),
            drop1m=int((drop>1.).sum()),drop2m=int((drop>2.).sum()),strong_original_worsened=int(((proof['near']>=3)&~proof['free']&(drop>.1)&~asset).sum()))
        np.savez_compressed(Q/(site+'_evidence.npz'),**proof)
    checks=verify(v,f,t.bounds,w.size*2)
    stats.update(hard_centres=int(hard.sum()),lower_support_centres=int(np.isfinite(peak).sum()),active_upper_cells=int(np.isfinite(top).sum()),changed=int(moved.sum()),old_observed_changed=int((moved&(t.ev==0)).sum()),old_observed_centres_gt10cm=int(((t.ev==0)&(abs((X[...,0]+X[...,2]-t.z[...,0]-t.z[...,2])*.5)>.1)).sum()),max_change_m=float(abs(X-t.z).max()))
    for keys,arr,name in [(EV,ev,'evidence'),(MAT,mat,'materials')]:checks[name]={k:int(v0)for k,v0 in zip(keys,np.bincount(arr,minlength=len(keys)))if v0}
    checks.update(riser_terrain=int((gp==10).sum()),riser_bank=int((gp==11).sum()))
    info=src['meta'];info.setdefault('correction_history',[]).append(dict(input=t.version,roster=ROUND,branch=D.name,sources=meta));info['group_names'].update({'8':'inferred_extension','9':'screened_clearance','12':'registered_target'})
    if os.environ.get('FOCUSED')=='1': info['group_names']['14']='corroborated_lower_layer'
    info.update(topology=checks,method='terrain-v4 development branch, constrained dry estimate within corroborated training depth; unchanged water and vehicle pads',correction_sources=meta)
    path=put(OUT,site,'Terrain','terrain',v,f,np.asarray(MAT)[mat],np.asarray(EV)[ev],gp,meta=info)
    sig=sha(path)
    np.savez(D/'sample'/(site+'.npz'),bounds=t.bounds,corners=X,step=.5,m=m,e=e2,g=g,materials=MAT,evidence=EV,terrain_sha=sig)
    dump(Q/(site+'.json'),dict(sha256=sig,previous=t.version,checks=checks,correction=stats))
    np.savez_compressed(Q/(site+'.npz'),z=z,group=g,water=w,evidence=e2,mat=m,actual_centers=.5*(X[...,0]+X[...,2]),peak=peak,beam=beam,top=top,asset=asset,moved=moved)
    dump(OUT/site/'ready.json',dict(site=site,sha256=sig,kind='terrain',objects=1,count=1,topology=checks,version='terrain-v4'))
    print(site,'ready',stats,'seconds',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:process(s)
