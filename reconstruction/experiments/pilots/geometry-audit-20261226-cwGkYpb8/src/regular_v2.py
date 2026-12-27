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

from balanced import groups,frame,box_world,low_patch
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
