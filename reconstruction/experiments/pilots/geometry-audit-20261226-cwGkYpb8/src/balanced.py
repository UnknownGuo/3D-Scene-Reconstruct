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
def low_patch(Q,X,R,costs=(1.,.09)):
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
                    # Minimize total wrong assignments after bounding low-tier omissions.
                    # A one-point margin below the 10 percent tail keeps the upper deck from
                    # hiding mistakes on the narrow lower storey.
                    cost=costs[0]*miss+extra+(int(i>0)+int(i==3))*2+(how!='main')*2
                    for t in np.where((miss<=costs[1]*len(L)) & (extra<=.33*(len(L)-miss)),cost,np.inf).argsort()[:4]:
                        if extra[t]>.33*(len(L)-miss[t]) or miss[t]>costs[1]*len(L):continue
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
