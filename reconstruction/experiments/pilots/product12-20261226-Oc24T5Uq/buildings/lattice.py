"""Continuous multi-plane roofs. Recover supported convex and concave break lines.
A plane tournament is represented by the maximum of several lower envelopes.
No raster, triangle elevation interpolation or site-specific building templates.
"""
from domains import *
from profile import LEG,improved
from pieces import extrude_top
from short import collapse,simplify_valid
from constrained import section
from shapely.ops import linemerge
def exposure(c):
    q=c['q'];site,uid=q['site'],q['oid']
    old=split(q['v'],q['f'])
    lookup=SIX/site/'objects'/uid/'case.json'
    if lookup.exists():P0=sh.from_geojson(load(lookup)['roof'])
    else:
        v,f=q['v'],q['f'];a=normal(v,f)
        P0=sh.union_all(sh.polygons(v[f[a[:,2]>.12*np.linalg.norm(a,axis=1)],:2]))
    # Require the recovered outline to be consistent with the occupied silhouette.
    need(P0.geom_type=='Polygon' and P0.is_valid and P0.area>3,'not a single roof field')
    need(not any(r['role']=='post'for r in q['meta']['parts']),'protect lower passage')
    need(len(old)<=2,'multipart shell')
    P=sh.orient_polygons(P0.simplify(.01))
    need(P.symmetric_difference(P0).area<.02*P.area,'outline')
    return P
def surface(planes,wings,XY,labels=False):
    heights=XY[:,:2]@planes[:,:2].T+planes[:,2]
    clips=[]
    if isinstance(wings,dict):clips=wings['clips'];wings=wings['lower']
    a=np.column_stack([heights[:,w].min(1)for w in wings])
    if labels:
        z=a.argmax(1)
        lab=np.full(len(XY),-1,'i4')
        for j,w in enumerate(wings):
            m=z==j
            lab[m]=np.array(w)[heights[m][:,w].argmin(1)]
        val=a.max(1)
        for w in clips:
            high=heights[:,w].max(1);m=high<val
            lab[m]=np.array(w)[heights[m][:,w].argmax(1)]
            val=np.minimum(val,high)
        return lab
    val=a.max(1)
    for w in clips:val=np.minimum(val,heights[:,w].max(1))
    return val
def prepare_data(c,max_n=10000):
    X,N=c['X'],c['N']
    i=np.flatnonzero(c['masks']['roof']&(abs(N[:,2])>.65))
    need(len(i)>=48,'no supported planar sample')
    if len(i)>max_n:i=np.sort(np.random.default_rng(491).choice(i,max_n,replace=False))
    p=X[i];normal=N[i];normal=normal*np.sign(normal[:,2:])
    return p,normal
def sample_planes(X,N,maxplanes=16):
    # Seeds from spatially distributed tangent neighborhoods. Sequential IRLS on the
    # selected inliers provides a measured SVD-independent plane per support.
    n=len(X);rng=np.random.default_rng(2345);center=X[:,:2].mean(0);A=np.c_[X[:,:2]-center,np.ones(n)]
    Z=X[:,2];order=rng.permutation(n);seeds=order[:min(n,1100)]
    d,ix=cKDTree(X[:,:2]).query(X[seeds,:2],k=min(24,n),workers=1)
    a=A[ix];b=Z[ix];t=a.transpose(0,2,1)
    coef=np.linalg.solve(t@a+np.eye(3)*1.e-8,t@b[:,:,None])[:,:,0]
    ok=np.median(abs((a*coef[:,None,:]).sum(2)-b),axis=1)<.14
    seed=coef[ok&(np.linalg.norm(coef[:,:2],axis=1)<1.2)];need(len(seed),'no tangent seed')
    reps=order[:min(3000,n)];inlier=(abs(A[reps]@seed.T-Z[reps,None])<.12)
    sn=np.c_[-seed[:,:2],np.ones(len(seed))];sn/=np.linalg.norm(sn,axis=1,keepdims=True)
    inlier &= N[reps]@sn.T>.935
    free=np.ones(n,bool)
    records=[];threshold=max(13,int(n*.012))
    step=0
    while len(records)<maxplanes and step<maxplanes*3:
        step+=1
        ids=free[reps]
        if not ids.any():break
        count=inlier[ids].sum(0);j=count.argmax()
        if count[j]<max(5,threshold*len(reps)/n*.55):break
        p=seed[j];inlier[:,j]=False
        for tol in (.22,.14,.115,.105):
            normal=np.r_[-p[:2],1.];normal/=np.linalg.norm(normal)
            chosen=free & (N@normal>.925)&(abs(A@p-Z)<tol)
            if chosen.sum()<threshold:break
            p=np.linalg.lstsq(A[chosen],Z[chosen],rcond=None)[0]
        if chosen.sum()<threshold:continue
        if np.linalg.norm(p[:2])>1.25:continue
        r=abs(A@p-Z);inl=free&(r<.135)&(N@normal>.935)
        if inl.sum()<threshold:continue
        if any(np.quantile(abs(A[inl]@(p-q)),.75)<.1 for q,m in records):
            free[inl]=False;continue
        records.append((p.copy(),int(inl.sum())));free[inl]=False
    need(records,'no planes')
    planes=np.asarray([r[0]for r in records]);planes[:,2]-=planes[:,:2]@center
    return planes,[r[1]for r in records]
def learn(c):
    p,N=prepare_data(c);planes,support=sample_planes(p,N)
    H=p[:,:2]@planes[:,:2].T+planes[:,2];z=p[:,2]
    near=np.argmin(abs(H-z[:,None]),axis=1)
    idx=np.flatnonzero(abs(H[np.arange(len(z)),near]-z)<.14)
    sets=H[idx]>=H[idx,near[idx],None]-.015
    sets,n=np.unique(sets,axis=0,return_counts=True)
    keep=[np.flatnonzero(s).tolist()for s,m in zip(sets,n)if m>=max(3,len(z)*.0008)]
    need(keep,'no consistent envelope')
    # Approximate a continuous piecewise planar field with very few clauses.
    values=np.column_stack([H[:,g].min(1)for g in keep])
    def penalty(d):return np.minimum(1.,abs(d))+.55*np.minimum(.85,np.maximum(d-.14,0.))
    y=np.full(len(z),z.min()-1.);clauses=[];total=penalty(y-z).sum()
    for _ in range(min(18,len(keep))):
        test=np.maximum(y[:,None],values);loss=penalty(test-z[:,None]).sum(0);j=int(np.argmin(loss))
        if total-loss[j]<max(1.,.0018*len(z)):break
        clauses.append(keep[j]);y=test[:,j];total=loss[j]
    need(clauses,'no explainable tiles')
    for i in range(len(clauses)-1,-1,-1):
        subset=clauses[:i]+clauses[i+1:]
        if not subset:continue
        test=surface(planes,subset,p);loss=penalty(test-z).sum()
        if loss<=total+.0012*len(z):y=test;clauses=subset;total=loss
    active=sorted(set(a for g in clauses for a in g))
    fitted=planes[active];clauses=[[active.index(k)for k in g]for g in clauses]
    spec=dict(kind='measured_envelope',planes=fitted,wings=clauses,inlier_support=[support[j]for j in active],n=len(z),fit=robust_stats(abs(y-z)))
    return spec
def refine(c,spec):
    X,N=prepare_data(c);z=X[:,2];planes=np.asarray(spec['planes']);wings=spec['wings']
    H=X[:,:2]@planes[:,:2].T+planes[:,2]
    y=surface(planes,wings,X)
    low_idx=np.flatnonzero((y-z>.14)&(np.min(abs(H-z[:,None]),axis=1)<.16))
    need(len(low_idx)>8,'no measured overrun')
    order=np.argmin(abs(H[low_idx]-z[low_idx,None]),axis=1)
    cover=H[low_idx]<=H[low_idx,order,None]+.015
    masks,n=np.unique(cover,axis=0,return_counts=True)
    variants=[np.flatnonzero(m).tolist()for m,nn in zip(masks,n)if nn>=4]
    need(variants,'no measured clipping intersections')
    def cost(x):
        r=x-z[:,None]
        return np.minimum(1.,abs(r))+.95*np.minimum(.65,np.maximum(r-.16,0.))
    raw=np.column_stack([H[:,i].max(1)for i in variants])
    records=[];err=cost(y[:,None]).sum()
    for q in range(min(len(variants),10)):
        hit=np.minimum(raw,y[:,None]);loss=cost(hit).sum(0);j=np.argmin(loss)
        if err-loss[j]<max(1.,.00012*len(y)):break
        records.append(variants[j]);err=loss[j];y=hit[:,j]
    need(records,'no supported upper clipping')
    return dict(spec,kind=spec['kind']+'_valleys',wings=dict(lower=wings,clips=records),n_fit=len(X),fit=robust_stats(abs(y-z)))
def partition(P,spec):
    planes=np.asarray(spec['planes']);wings=spec['wings']
    bounds=np.array(P.bounds).reshape(2,2);center=bounds.mean(0);radius=np.linalg.norm(np.ptp(bounds,axis=0))
    lines=[P.exterior,*list(P.interiors)]
    for i,a in enumerate(planes):
        for b in planes[:i]:
            n=a-b;L=np.linalg.norm(n[:2])
            if L<1.e-8:continue
            n=n/L;dist=center@n[:2]+n[2]
            if abs(dist)>radius*.55:continue
            pt=center-dist*n[:2];direction=np.array([-n[1],n[0]])*radius
            lines.append(sh.LineString([pt-direction,pt+direction]))
    Y=sh.node(sh.MultiLineString(lines))
    cells=sh.get_parts(sh.polygonize(sh.get_parts(Y)))
    centers=sh.point_on_surface(cells)
    i=sh.contains(P,centers)&(sh.area(cells)>1.e-10)
    xy=sh.get_coordinates(centers[i]);labels=surface(planes,wings,xy,True)
    parts0=[sh.union_all(cells[i][labels==j])for j in np.unique(labels)]
    # Dissolve all hidden intersections before triangulation. A shared arc is simplified
    # once for both incident tiles; no independent vertex snapping.
    borders=sh.union_all([p.boundary for p in parts0])
    merged=sh.line_merge(borders)
    edges=sh.simplify(sh.get_parts(merged),.00008,preserve_topology=True)
    complete=sh.node(sh.MultiLineString(edges.tolist()))
    cells=sh.get_parts(sh.polygonize(sh.get_parts(complete)))
    cells=cells[sh.contains(P,sh.point_on_surface(cells))&(sh.area(cells)>1.e-9)]
    need(abs(sum(p.area for p in cells)-P.area)<max(.002,P.area*.00005),'roof partition coverage')
    spec['panels']=len(cells)
    h=lambda x:surface(planes,wings,x)
    S=LEG['Shell']();area=[]
    for j,polygon in enumerate(cells):
        S.face(polygon,h,j+1)
        area.append(polygon.area)
    v,f,tag=S.make()
    v,f=collapse(v,f,.00023)
    dx=normal(v,f)
    thin=dx[:,2]<=1.e-10
    if thin.any():
        need(np.max(abs(dx[thin,2]))<.00005,'folded profile')
        v,f=compact(v,f[~thin])
    return v,f
def lower_wall(c,v,f):
    q=c['q'];v0=q['v'];f0=q['f'];n=normal(v0,f0)
    upper=(n[:,2]>.3*np.linalg.norm(n,axis=1))
    z0=min(float(v[:,2].min()),float(np.quantile(v0[f0[upper],2],.015)))-.16
    need(z0>v0[:,2].min()+.45,'low roof conflicts with base')
    if c.get('use_vertical',False):
        w,g=extrude_top(v,f,v0[:,2].min())
        need(len(split(w,g))==1,'multiple roofs')
        return w,g,z0
    wall=solid(v0,f0).trim_by_plane((0.,0.,-1.),-z0)
    need(wall.status()==mf.Error.NoError,'original wall')
    top=solid(*extrude_top(v,f,z0-.025))
    merged=(wall+top).simplify(.00014)
    need(merged.status()==mf.Error.NoError and not merged.is_empty(),'weld')
    w,g=mesh(merged)
    w,g,dec,_,_=simplify_valid(w,g)
    need(len(split(w,g))==1,'roof detachment')
    return w,g,z0
def synthesize(c,mode):
    q=c['q'];p=exposure(c)
    refine0=mode.endswith('_valley');mode=mode.removesuffix('_valley')
    if mode=='learn':spec=learn(c)
    else:
        d=SIX/q['site']/'objects'/q['oid'];a=d/'adaptive/full.json'
        cfg=load(a)['shape']if mode=='compound' else load(d/'fit.json')
        if mode=='compound':need(cfg['kind']=='compound_hip','unavailable')
        planes=cfg['planes'];wings=cfg.get('wings')or[list(range(len(planes)))]
        spec=dict(kind='measured_'+cfg['kind'],planes=planes,wings=wings,source=str(a if mode=='compound'else d/'fit.json'))
    if refine0:spec=refine(c,spec)
    v,f=partition(p,spec)
    try:
        w,g,datum=lower_wall(c,v,f)
    except ValueError as ex:
        q0=c['foot'];change=q0.symmetric_difference(p)
        need(change.area<.007*p.area,'cannot replace overhang by direct extrusion')
        w,g,datum=lower_wall(dict(c,use_vertical=True),v,f)
        spec.update(alternate_wall='vertical eave extrusion',outline_change_m2=change.area,previous_error=str(ex))
    if spec.get('alternate_wall') and c['foot'].difference(p).area>.02:
        spec['warning']='changes wall envelope'
    spec.update(cut_z=datum,lower_source='active stage-1 solid, upper side clipped at the roof/wall transition',input_area=p.area)
    return improved(q,w,g,spec,c['t'])
