"""One-sided analytic bounds from corroborated free segments, development experiment only.
Inputs fixed in the archive. Use only primary camera rays to limit an earlier proposal.
Never relabel missing support as observed. The full training crop and two neighborhoods are rechecked.
"""
from trials import *
from seat import closure
from short import simplify_valid
from scipy.optimize import least_squares
import traceback
OLD=M/'final4h/lod22'
def supports(c):
    ids=[i for i,h in enumerate(c['pick'])if h['role']=='primary']
    return dict(c,reference=[c['reference'][j]for j in ids],pick=[c['pick'][j]for j in ids])
def rays(c,x):
    rows=[];nv=len(c['reference']);n=normal(x['v'],x['f']);n/=np.linalg.norm(n,axis=1,keepdims=True)
    for j,(e,cam,D,A,Q,ai) in enumerate(c['reference']):
        B,bi=screen(x,e,cam,D.shape)
        i,k=np.where(np.isfinite(D)&(B<Q)&(B<D-.5)&(B<np.minimum(Q,A)-.30))
        if not len(i):continue
        X,ray=unproject(k,i,B[i,k],e,cam)
        d=D[i,k];back=cam['C']+d[:,None]*ray
        normals=n[bi[i,k]]
        cosine=-np.sum(normals*ray,axis=1)/np.linalg.norm(ray,axis=1)
        origin=np.full(len(i),j,'i4')
        secondary=other_support(c,back,origin)
        # End of the inner ray interval. Never extend behind the old scene or within the
        # 25 cm depth uncertainty band at the observed surface.
        stop=np.minimum(d-.25,np.minimum(Q[i,k],A[i,k])-.03)
        S=cam['C']+stop[:,None]*ray
        mask=(secondary>=1)&(cosine>.18)
        if mask.any():rows.append(tuple(a[mask]for a in (X,S,back,origin,secondary,cosine,abs(normals[:,2])<.12,ray,B[i,k],A[i,k],Q[i,k],d,k,i)))
    if not rows:return {}
    return dict(zip(('front','end','rear','view','corroboration','cos','wall','ray','proposal','old','neighbor','measured','u','v'),map(np.concatenate,zip(*rows))))
def get_regions(c,r):
    p=r['front'];views=r['view'];tree=cKDTree(p)
    # 0.5 m evaluation cells can link diagonally. Resolve clusters at a slightly larger
    # isotropic radius, on actual primary rays only. Do not require a full validation score to cut.
    n,g=connected_components(tree.sparse_distance_matrix(tree,.80,output_type='coo_matrix'),directed=False)
    D=spread(c['pick'])
    for j in np.argsort(-np.bincount(g)):
        m=np.flatnonzero(g==j)
        if len(m)<12:break
        v=np.unique(views[m])
        if len(v)<3 or not D[np.ix_(v,v)].any():continue
        yield m
def cap(c,r,m,proof):
    # Recover a local planar return near the previous roof from the observed free interval.
    A=r['front'][m];B=r['end'][m]
    paths=A[None]+(B-A)[None]*np.linspace(0.,1.,5)[:,None,None]
    X=paths.reshape(-1,3)
    q=c['q'];t=c['t'];z,labels=project_roof(q,X)
    ok=np.isfinite(z)&(z<=X[:,2]+.15)&(z>=X[:,2]-1.50)
    proof.update(grounded_fraction=float(ok.mean()),center=A.mean(0),rays=int(len(m)),views=int(len(np.unique(r['view'][m]))),
                 wall_rays=int(r['wall'][m].sum()),extent=np.ptp(A,axis=0))
    need(ok.mean()>=.45,'most rays cross an undefined or distant surface, e.g. lateral facade loss')
    xy=X[ok,:2];zz=z[ok];ctr=xy.mean(0)
    hull=sh.minimum_rotated_rectangle(sh.multipoints(xy))
    need(hull.area>.08,'insufficient extent for an identifiable plane')
    corners=sh.get_coordinates(sh.orient_polygons(hull))[:-1]
    e=np.roll(corners,-1,axis=0)-corners
    need(np.linalg.norm(e,axis=1).min()>.12,'corner or string of samples')
    # Independently check support from primary depth points near the pre-regularization
    # shell. They can confirm a roof segment but cannot certify an invisible junction.
    U=c['X'][c['masks']['roof']];mask=sh.dwithin(sh.points(U[:,:2]),hull,.45)
    points=U[mask];h0,_=project_roof(q,points)
    points=points[abs(h0-points[:,2])<.25]
    proof.update(region_area_m2=hull.area,nearby_grounded_points=len(points))
    L=np.c_[xy-ctr,np.ones(len(xy))];slope=np.linalg.lstsq(L,zz,rcond=None)[0]
    sol=least_squares(lambda p:L@p-zz,slope,loss='soft_l1',f_scale=.08)
    trend=sol.x
    need(np.linalg.norm(trend[:2])<=1.6,'vertical transition cannot be a roof cap')
    ref=L@trend
    # Lower the plane only by the amount required to clear the corroborated inner
    # interval. Keep 5% trim to avoid a solitary unbounded rear return.
    over=ref-X[ok,2];offset=max(0.,float(np.quantile(over,.95)))
    trend[2]-=offset
    proof.update(prior_fit_med=float(np.median(abs(ref-zz))),additional_drop=offset)
    need(proof['prior_fit_med']<.24 and offset<.30,'multiple distinct elevations or no safe clearance')
    trend[2]-=ctr@trend[:2]
    # Each inferred closure is bounded by four intersecting returns. These planes
    # are geometric joins, not estimates of actual fascia detail.
    N=np.column_stack([e[:,1],-e[:,0]])/np.linalg.norm(e,axis=1,keepdims=True)
    bound=trend+1.6*np.c_[N,-(N*corners).sum(1)-.12]
    planes=np.vstack([trend,bound])
    proof.update(planes=planes,geometry_source='corroborated free intervals + legacy surface for local tangent; inferred transitions',
                  extent_basis='oriented rectangle + 12 cm halo, return slope 1.6',cropped_prior=int(ok.sum()))
    z0=xy@trend[:2]+trend[2]
    floor=t(xy,side='high')
    need(np.isfinite(floor).all() and np.min(z0-floor)>.50,'cuts a wall base or unsupported edge')
    return planes
def trim(q,planes):
    box=bbox(q)
    cutter=mf.Manifold.cube(tuple(box[1]-box[0]+4)).translate(tuple(box[0]-2.))
    for a,b,c in planes:
        n=np.array([-a,-b,1.]);size=np.linalg.norm(n)
        cutter=cutter.trim_by_plane(tuple(n/size),float(c/size))
    need(not cutter.is_empty()and cutter.status()==mf.Error.NoError,'empty clip')
    return cutter
def retriangulate(v,f):
    # Keep all coordinates. A Boolean cut can leave a point almost on the long edge of
    # two coplanar triangles. Its orientation may reverse after export to float32.
    f=f.copy();out=[]
    norm=normal(v,f);area=np.linalg.norm(norm,axis=1)
    lengths=np.linalg.norm(v[f]-v[np.roll(f,-1,axis=1)],axis=2)
    high=area/lengths.max(axis=1)
    for i in np.flatnonzero(high<.00002):
        tri=f[i];j=np.argmax(lengths[i]);a,b,c=np.roll(tri,-j)
        pair=np.flatnonzero((f==a).any(1)&(f==b).any(1))
        if len(pair)!=2:continue
        k=pair[pair!=i][0];d=next(x for x in f[k]if x!=a and x!=b)
        if ((f==c).any(1)&(f==d).any(1)).any():continue
        plane=norm[k]/area[k];height=abs((v[c]-v[a])@plane)
        nf=np.array([[a,d,c],[d,b,c]])
        if height>1.e-8 or min(normal(v,nf)@plane)<area[i]*10:continue
        if np.min(normal(f32(v),nf)@plane)<=0.:continue
        out.append(dict(pair=[i,k],opposite=d,plane_error=height,prior_height=high[i]))
        f[[i,k]]=nf
    return f,out
def clip(c,x,bounds,proof):
    prior=solid(x['v'],x['f']);original=prior.volume()
    g=prior
    for a in bounds:g=g-trim(x,a)
    need(g.status()==mf.Error.NoError and not g.is_empty(),'cut operation')
    v,f=mesh(g)
    f,proof['coplanar_flips']=retriangulate(v,f)
    v,f,clean,q0,q1=simplify_valid(v,f)
    need(len(split(v,f))==1,'roof separation')
    obj=dict(x,v=v,f=f)
    new=solid(v,f)
    magnitude=original-new.volume()
    new_ext=(new-prior).volume()
    proof.update(removed_m3=magnitude,added_m3=new_ext,clean=clean)
    need(magnitude>.0001 and new_ext<1.e-5,'not a subtraction')
    ids,names,n=regular_groups(v,f)
    md={k:a for k,a in x['meta'].items()if k not in ('precision','decision','group_names','group_counts','surface_support')}
    md.update(quality=q0,quality_float32=q1,group_names=names,group_counts=n,method='ray_cap',fit=dict(md['fit'],base_method=md['fit']['kind'],
          kind='bounded_free_space_cap',cap_rules=bounds),scope='diagnostic, no replacement')
    obj.update(meta=md,groups=ids,evidence='inferred',mat='concrete')
    t=c['t']
    foot0=feet(c['q'],t);foot1=feet(x,t);foot2=feet(obj,t)
    proof.update(change_from_proposal_m2=foot2.symmetric_difference(foot1).area,change_from_source_m2=foot2.symmetric_difference(foot0).area,
                 previous_change_m2=foot1.symmetric_difference(foot0).area,foot=closure(obj,t))
    need(proof['foot']['worst']<=.001 and proof['change_from_proposal_m2']<.001,'base or support changed')
    def roof_area(q):
        n=normal(q['v'],q['f']);k=n[:,2]>.12*np.linalg.norm(n,axis=1)
        return sh.union_all(sh.polygons(q['v'][q['f'][k],:2]))
    p=roof_area(x);w=roof_area(obj);before=roof_area(c['q'])
    proof.update(lost_coverage_m2=p.difference(w).area,lost_from_baseline_m2=before.difference(w).area,previous_loss_m2=before.difference(p).area)
    need(proof['lost_coverage_m2']<.001,'lost roof coverage')
    return obj
def single(s,k,src,out,basis,active,t,info):
    q=basis[k];c=fixed(q,t,info);reference(c,basis)
    before=shape_stats(q,c,c['old'])[0]
    # Use the predeclared order. Earlier recovery preserving the shell before a basic proposal.
    pool={r['mode']:r for r in src['trials'] if r['generated']}
    x=next((item for item in pool.values() if item['reasons']==['corroborated_free_space_block']),None)
    h=dict(site=s,id=k,terrain_sha=t.version,old=before,domain=c['description'],regions=[],cohort='legacy non-planar interpolation not released; diagnostic only',
           archived=[dict(mode=r['mode'],generated=r['generated'],reasons=r['reasons'],issue=r.get('issue'))for r in src['trials']])
    if not x:
        h['decision']='other defects cannot be corrected with a free-space cap alone'
        return h
    h.update(mode=x['mode'],original=x['file'],original_sha=x['sha256'],original_rays=x['rays']['totals'],
             original_blocks=x['rays']['new_blocks'],original_measurement=x['measured'])
    need(sha(x['file'])==x['sha256'],'changed proposal')
    template=read(x['file'])
    cc=supports(c)
    primary=np.array([e['role']=='primary'for e in c['pick']])
    spread1=spread(cc['pick']).astype('i')
    sup=c['sup'][primary];support=(sup&((spread1@sup)>0)).any(0)
    cc.update(masks={'roof':c['masks']['roof']&support})
    rays0=rays(cc,template)
    if not rays0:
        h['decision']='insufficient primary observations'
        return h
    np.savez_compressed(out/(k+'_'+s+'.npz'),**rays0)
    h.update(primary_views=[a['i']for a in cc['pick']],n_primary=len(rays0['front']))
    bounds=[]
    for ids in get_regions(cc,rays0):
        row={'witness_ids':ids};h['regions'].append(row)
        try:
            a=cap(cc,rays0,ids,row);bounds.append(a);row.update(usable=True)
        except ValueError as ex:
            row.update(usable=False,reason=str(ex))
    if not bounds:
        h['decision']='no supported cap'
        return h
    try:
        r=clip(c,template,bounds,h)
        h['tested']=score(c,r,before,basis,out,'ray_cap')
        reference(c,active)
        h['against_live_neighbors']=stats(c,r)
        h['against_live_volumes']=check_neighbors(r,active)
        h['decision']='provisional diagnostic pass'if h['tested']['eligible']and not h['against_live_neighbors']['new_blocks']['serious']and not h['against_live_volumes']['intersections']else 'reject'
    except Exception as issue:
        h.update(decision='geometry exception',reason=str(issue)[:2500],traceback=traceback.format_exc()[:1200])
    return h
def run(out):
    out.mkdir(exist_ok=False)
    rows=[]
    for s in SITES:
        b=inventory(s);active={**b,**inventory(s,OLD)};t=Terrain(s);info=cache(s)
        reg=load(OLD/s/'decisions.json')['decisions']
        for row in reg:
            k=row['id'];base=b[k]
            result=dict(site=s,id=k,selected=row['replace'],nonplanar=False,runs=[])
            rows.append(result)
            if row['replace']:continue
            prec,_=coherent(base)
            result['violations']=prec['roof']['violations']
            if not result['violations']:continue
            result['nonplanar']=True
            src=load(row['review']);seen={}
            for tr in src['trials']:
                rec=dict(mode=tr['mode'],generated=tr['generated'],before=tr['reasons'])
                result['runs'].append(rec)
                if not tr['generated']or tr['reasons']!=['corroborated_free_space_block']:continue
                x=read(tr['file'])
                digest=hashlib.sha256(x['v'].tobytes()+x['f'].tobytes()).hexdigest()
                if digest in seen:
                    rec.update(duplicate_of=seen[digest]);continue
                seen[digest]=tr['mode']
                folder=out/s/k/tr['mode'];folder.mkdir(parents=True)
                answer=single(s,k,dict(src,trials=[tr]),folder,b,active,t,info)
                path=folder/'outcome.json';save(path,answer)
                rec.update(outcome=str(path),sha=sha(path),decision=answer['decision'])
                print(s,k,tr['mode'],answer['decision'],answer.get('reason'),len(answer['regions']))
    save(out/'inventory.json',dict(input=str(OLD),scope='All retained registered bodies with one or more non-planar roof groups. All distinct prior geometries blocked solely by witnessed obstruction. Others retained with their reasons.',objects=rows))
if __name__=='__main__':run(M/sys.argv[1])
