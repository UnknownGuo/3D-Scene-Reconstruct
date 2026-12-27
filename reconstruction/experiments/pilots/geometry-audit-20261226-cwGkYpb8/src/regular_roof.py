"""Editable, training-only plane/roof fitting. No case-specific branches.
The observations used to fit a fold are supplied by the caller. Fixed assessment
masks, withheld heights, old model scores, RGB names and building IDs are not inputs.
"""
from foundation import *
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from rhythm import local,back
import structure

def groups(x,d):
    if not len(x):return []
    edges=cKDTree(x).query_pairs(d,output_type='ndarray')
    n,cl=connected_components(coo_matrix((np.ones(len(edges)),edges.T),shape=(len(x),len(x))),directed=False)
    return sorted([np.nonzero(cl==i)[0]for i in range(n)],key=len,reverse=True)

def frame(poly,R):
    a=sh.get_coordinates(poly)@R
    return dict(R=R,lo=a.min(0),extent=np.ptp(a,0))
def box_world(T,low,high):
    return sh.orient_polygons(sh.Polygon(back(T,sh.get_coordinates(sh.box(*low,*high)))))
def low_patch(Q,X,R):
    # A spatially coherent, mostly planar low mode. A shallow recess or
    # isolated returns at ground height do not establish a new storey.
    e=X[:,2]-structure.predict(R,X)
    lo=np.flatnonzero(e< -1.8)
    if len(lo)<24 or len(lo)>.38*len(X):return None
    blocks=groups(X[lo,:2],.70)
    if not len(blocks) or len(blocks[0])<max(.65*len(lo),24):return None
    idx=lo[blocks[0]]
    level=np.median(X[idx,2]);band=abs(X[idx,2]-level)<.35
    if band.mean()<.82:return None
    idx=idx[band];L=X[idx]
    if len(L)<24 or np.ptp(np.quantile(L[:,2],[.05,.95]))>.48:return None
    H=X[e>=-1.]
    if len(H)<len(L)*1.6:return None
    tree=cKDTree(L[:,:2])
    axes0=np.array(R['T']['R'])
    variants=[('main',axes0)]
    # Permit a separately evidenced wing axis, still using orthogonal joints.
    orient=axes(sh.MultiPoint(L[:,:2]).convex_hull)
    if abs((orient.T@axes0)[0]).max()<.999:variants.append(('wing',orient))
    proposals=[]
    for how,orient in variants:
        T=frame(Q,orient)
        l=local(T,L);h=local(T,H)
        for axis in range(2):
            for side in (-1,1):
                width=T['extent'][axis]
                a=l[:,axis] if side<0 else width-l[:,axis]
                b=h[:,axis] if side<0 else width-h[:,axis]
                if np.quantile(a,.02)>max(.92,.18*np.ptp(a)) or np.median(a)>.40*width:continue
                # Select the free coordinate of the T-junction continuously;
                # it need not coincide with a pre-existing eave vertex.
                low,high=np.quantile(l[:,1-axis],[.005,.995])+[-.10,.10]
                step=np.clip(np.median(cKDTree(L[:,:2]).query(L[:,:2],k=2)[0][:,1])*.23,.03,.10)
                ends=[(-20.,T['extent'][1-axis]+20.),(low,T['extent'][1-axis]+20.),(-20.,high),(low,high)]
                for i,(a0,a1) in enumerate(ends):
                    mask=(h[:,1-axis]>a0)&(h[:,1-axis]<a1)
                    bs=np.sort(b[mask]);ls=np.sort(a[(l[:,1-axis]>a0)&(l[:,1-axis]<a1)])
                    ds=np.arange(np.quantile(a,.79),np.max(a)+.20,step)
                    miss=len(L)-np.searchsorted(ls,ds)
                    extra=np.searchsorted(bs,ds)
                    # Robust balanced cost. Do not let a much larger upper deck
                    # hide mistakes on the narrow lower storey.
                    cost=3*miss+extra+(int(i>0)+int(i==3))*2+(how!='main')*2
                    for t in cost.argsort()[:3]:
                        if extra[t]>.33*(len(L)-miss[t]) or miss[t]>.16*len(L):continue
                        ll=np.array([a0,a0]);hh=np.array([a1,a1])
                        ll[axis],hh[axis]=(-20.,ds[t]) if side<0 else (width-ds[t],width+20.)
                        box=box_world(T,ll,hh)
                        lowQ=sh.intersection(Q,box);highQ=sh.difference(Q,box)
                        if any(p.geom_type!='Polygon'or not p.is_valid or p.interiors or p.is_empty for p in [lowQ,highQ]):continue
                        if lowQ.area>.39*Q.area or lowQ.area<1.:continue
                        bound=lowQ.boundary.intersection(highQ.boundary)
                        knots=sh.get_coordinates(sh.segmentize(lowQ,.25))
                        dist=tree.query(knots)[0]
                        if dist.max()>1.6 or np.quantile(dist,.95)>1.25:continue
                        # Both regions must reach the exterior and share a single chain.
                        if bound.length<.45 or Q.exterior.distance(lowQ)>.0001:continue
                        feature=sh.get_parts(bound)
                        if not len(feature):continue
                        seg=sh.line_merge(bound)
                        if seg.geom_type!='LineString':continue
                        nodes=sh.get_coordinates(seg);endpoints=nodes[[0,-1]]
                        if max(sh.distance(Q.exterior,sh.points(endpoints)))>.0001:continue
                        key=(float(cost[t])+.35*bound.length,how,i,float(ds[t]))
                        info=dict(foot=sh.to_geojson(sh.orient_polygons(lowQ)),upper=sh.to_geojson(sh.orient_polygons(highQ)),
                              mode='straight' if len(nodes)==2 else 'orthogonal',axis_source=how,axis=axis,side=side,
                              joints=nodes,level=level,miss=int(miss[t]),high_inside=int(extra[t]),n_train_low=len(L),
                              n_all_deep=len(lo),max_support_m=float(max(dist)),training_cost=key[0],
                              source='inferred',evidence='coherent low plateau connected to eave')
                        proposals.append((key,info))
    if not proposals:return None
    winner=min(proposals,key=lambda p:p[0])[1]
    winner['tested']={h:min([key[0]for key,item in proposals if item['mode']==h],default=None)for h in ('straight','orthogonal')}
    return winner

def boxes(Q,X,R):
    E=X[:,2]-structure.predict(R,X)
    ids=np.flatnonzero((E>.33)&(E<4.5)&sh.contains_xy(Q.buffer(-.04),*X[:,:2].T))
    accepted=[];dismissed=[]
    for g in groups(X[ids,:2],.55):
        if len(g)<9:break
        x=X[ids[g]];cap=np.quantile(x[:,2],.70)
        high=abs(x[:,2]-cap)<.20;H=x[high]
        note=dict(n=len(g),n_flat=len(H),center=x[:,:2].mean(0),z70=cap,source='unknown')
        def skip(why):dismissed.append(dict(**note,reason=why))
        if len(H)<9 or high.mean()<.41:skip('flat top not supported');continue
        mz=float(np.median(H[:,2]))
        T=R['T'];uv=local(T,H)
        a,b=np.quantile(uv,[.015,.985],axis=0)
        if min(b-a)<.29 or max(b-a)>10:skip('extent');continue
        # Resolve elevated returns only where a box is supported and separated
        # from the roof boundary and other features. Do not infer its purpose.
        best=None
        for orient in [np.array(T['R']),axes(sh.MultiPoint(H[:,:2]).convex_hull)]:
            B=frame(Q,orient)
            uv=local(B,H);alluv=local(B,X)
            a,b=np.quantile(uv,[.015,.985],axis=0)
            for pad in (.055,.115,.19):
                lo,hi=a-pad,b+pad
                if (hi-lo).min()<.39:continue
                good=((alluv>=lo)&(alluv<=hi)).all(1)
                consistent=good&(abs(X[:,2]-mz)<.30)
                if consistent.sum()<.56*good.sum() or consistent.sum()<8:continue
                pq=box_world(B,lo,hi)
                if not Q.buffer(-.035).contains(pq)or pq.area<.25:continue
                if any(pq.distance(sh.from_geojson(r['foot']))<.06 for r in accepted):continue
                if min(mz-structure.predict(R,sh.get_coordinates(pq)))<.14:continue
                if np.max(cKDTree(H[:,:2]).query(sh.get_coordinates(pq))[0])>1.5:continue
                gain=(np.minimum(abs(E[good]),1.5)-np.minimum(abs(X[good,2]-mz),1.5)).sum()
                score=gain-.23*pq.area-.12*(1-abs((orient.T@np.array(T['R']))[0,0]))
                if score>1. and (best is None or score>best[0]):
                    best=(score,dict(foot=sh.to_geojson(pq),elevation=mz,foot_area=pq.area,n_flat=len(H),n_cluster=len(g),
                                     train_inside=int(good.sum()),supported=int(consistent.sum()),source='inferred',
                                     height_spread=float(np.ptp(np.quantile(H[:,2],[.1,.9]))),gain_train=gain,
                                     evidence='planar top and rectangular support, no semantic assertion'))
        if best is None:skip('insufficient rectangle or perimeter conflict')
        else:accepted.append(best[1])
    return accepted,dismissed

def learn(Q,X,R,allow_steps=True,allow_boxes=True):
    need(R['kind']in ['deck','gable','hip','shed'],'not a plane roof')
    low=low_patch(Q,X,R)if allow_steps and R['kind']in ('deck','shed')else None
    high=sh.from_geojson(low['upper']) if low else Q
    upper=X if not low else X[X[:,2]>low['level']+1.]
    shape=R
    if low:
        candidate=structure.learn(Q,upper)
        if candidate['kind'] in ('deck','shed'):shape=candidate
    features,blocked=boxes(high,upper,shape)if allow_boxes else ([],[])
    return dict(shape=shape,low=low,boxes=features,unknown=blocked,training_count=len(X))

def confirm(model,rows,cams):
    """Full-data post-fit check. No depth from a held-out fold is used in its fit."""
    import perimeter,hypothesis
    first=[r for r in rows if r['role']=='primary']
    result=[];block=model['unknown'].copy()
    for item in model['boxes']:
        poly=sh.from_geojson(item['foot'])
        coords=sh.get_coordinates(poly)[:4]
        x,y=np.mgrid[.08:.92:7j,.08:.92:7j]
        xy=coords[0]+x.reshape(-1,1)*(coords[1]-coords[0])+y.reshape(-1,1)*(coords[3]-coords[0])
        z=np.full(len(xy),item['elevation'])
        vote=perimeter.counts(np.c_[xy,z],first,.25)
        yes=float(np.mean(vote['yes']>=2));behind=float(np.mean(vote['beyond']>=2))
        green=[]
        if yes>=.5:
            cams.need_rgb=True
            try:green=hypothesis.veg_check(first,xy,z)
            finally:cams.need_rgb=False
        record=dict(**item,agree2=yes,beyond2=behind,green_ratio=float(np.median(green))if green else None,primary_views=[r['raw'] for r in first])
        if yes<.5 or behind>.25 or (green and np.median(green)>.40):
            block.append(dict(record,reason='weak multiview evidence or possible vegetation',source='unknown'))
        else:result.append(record)
    return dict(model,boxes=result,unknown=block)

def predict(model,xy):
    out=structure.predict(model['shape'],xy)
    if model['low']:
        out[sh.contains_xy(sh.from_geojson(model['low']['foot']),*xy[:,:2].T)]=model['low']['level']
    for q in model['boxes']:
        out[sh.contains_xy(sh.from_geojson(q['foot']),*xy[:,:2].T)]=q['elevation']
    return out
