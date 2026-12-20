"""Geometry-only local elevation recovery. Distances in metres. No inference across blocked rays."""
from clockwork import wk,before,ev,get,dump,sha
from common import Grid
from scipy import ndimage as nd
from space import Evidence
import numpy as np
from pathlib import Path
st=np.ones((3,3),bool)
def open_air(holes,e):
    idx,_=nd.label(holes,st)
    outside=np.unique(idx[holes&nd.binary_dilation(~e,structure=st,border_value=1)])
    return holes&np.isin(idx,outside)
def inputs():
    d=dict(np.load(wk/'base.npz')); g=Grid(ev['grid']);assert g.s==.5
    f=dict(np.load(wk/'ground.npz'));gr=np.load(before/'grade.npz')
    v=d['valid'];floor=f['domain'];mp=np.load(wk/'map.npz');b=f['building']
    aux=np.load(wk/'support.npz'); n=gr['n'];z=gr['z']
    water=nd.maximum_filter((f['cat']==6)|(d['label']==6),3)
    block=(~v)|b|water|(aux['walls']>=3)
    # Height anchors are points; class votes alone do not confer measured height.
    known=floor&np.isin(f['cat'],[2,4,5])&~block
    anchors=known&(n>=1)&np.isfinite(z)&(abs(z-f['grade'])<.45)
    strong=anchors&(n>=3)&(aux['low']>=2)&f['observed_class']
    holes=d['e']&~floor&~b
    exterior=open_air(holes,d['e'])
    internal=holes&~exterior&v
    visible=holes&v&~mp['object']
    enclosed=visible&~open_air(visible|(d['e']&~v),d['e'])
    return dict(g=g,d=d,f=f,z=z,a=anchors,strong=strong,block=block,inside=internal,exterior=exterior,
                visible=visible,enclosed=enclosed,covered=holes&v&mp['object'],water=water)

def fit(r,c,z,a,block,cat,s=.5):
    # Nearest direct support in each angular sector. Stop at breaklines.
    N=len(r); nb=32
    phi=np.arange(nb)*2*np.pi/nb
    X=np.zeros((N,nb));Y=X.copy();Z=X.copy();K=X.astype(int)
    active=np.broadcast_to(~block[r,c,None],X.shape).copy()
    for t in np.arange(.5,18.01,.5):
        di=np.rint(t*np.sin(phi)/s).astype(int);dj=np.rint(t*np.cos(phi)/s).astype(int)
        ii=(r[:,None]+di).clip(0,z.shape[0]-1);jj=(c[:,None]+dj).clip(0,z.shape[1]-1)
        active&=~block[ii,jj]
        ok=active&a[ii,jj]
        Z[ok]=z[ii[ok],jj[ok]];K[ok]=cat[ii[ok],jj[ok]]
        u,w=np.nonzero(ok)
        X[u,w]=dj[w]*s;Y[u,w]=di[w]*s;active[ok]=False
        if not active.any():break
    valid=K>0;dist=np.hypot(X,Y);n=valid.sum(1)
    ang=np.sort(np.where(valid,np.arctan2(Y,X),10.),axis=1)
    gaps=np.diff(ang,axis=1)
    gap=np.maximum(np.where(ang[:,1:]<9,gaps,0).max(1),ang[:,0]+2*np.pi-ang[np.arange(N),np.maximum(n-1,0)])
    nearest=np.min(np.where(valid,dist,100),axis=1)
    weights=valid/(dist+1)
    A=np.stack((X,Y,np.ones_like(X)),axis=2)
    w=weights
    for _ in range(3):
        m=A.swapaxes(1,2)*w[:,None,:]
        coef=np.linalg.solve(m@A+np.eye(3)[None]*1e-10,(m@Z[:,:,None]))[:,:,0]
        residual=(Z-(A@coef[:,:,None])[:,:,0])*valid
        w=weights*np.minimum(1.,.16/(abs(residual)+1e-7))
    # Local moving plane with a bounded inverse-distance correction for curvature.
    W=w/(1+dist)
    pred=coef[:,2]+(residual*W).sum(1)/np.maximum(1e-6,W.sum(1))
    slope=np.linalg.norm(coef[:,:2],axis=1)
    rms=np.sqrt((residual**2*weights).sum(1)/np.maximum(weights.sum(1),1e-8))
    peak=np.max(abs(residual),axis=1)
    # Disallow step-like changes even if a steep ramp can fit two opposing sides.
    span=np.ptp(np.where(valid,Z,pred[:,None]),axis=1)
    steep=(span>.5)&(slope>.115)&(rms>.06)
    possible=(n>=6)&(gap<np.pi-1e-4)&(nearest<=10)&(slope<=.24)&(rms<.36)&(peak<.95)&~steep
    reliable=possible&(n>=12)&(gap<2.5)&(nearest<=5)&(rms<.145)&(peak<.42)&(slope<.17)
    score=np.column_stack([(weights*(K==k)).sum(1) for k in (2,4,5)])
    kind=np.array([2,4,5])[score.argmax(1)]
    kind[score.max(1)<.65*weights.sum(1)]=0
    status=np.where(reliable,2,np.where(possible,3,0)).astype('u1')
    return dict(status=status,pred=pred,kind=kind,distance=nearest,rms=rms,peak=peak,slope=slope,angle=gap,n=n)
def run(data,target):
    g=data['g']; f=data['f'];d=data['d']
    r,c=np.nonzero(target&data['inside']&~data['block'])
    chunks=[fit(r[i:i+2500],c[i:i+2500],data['z'],data['a'],data['block'],f['cat']) for i in range(0,len(r),2500)]
    q={k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
    xyz=np.c_[g.xy(r,c),q['pred']]
    ray=Evidence()
    free=ray.free(xyz,hard=True)|ray.free(xyz-[0,0,.5],hard=True)
    # Refuse likely structural or ambiguous sites; only interpolate between surrounding terrain.
    floor=np.load(wk/'floor.npz')['z']; h=np.load(wk/'elevated.npz')['height']
    high=(h[r,c]<q['pred']+1.5)
    consistent=abs(q['pred']-d['terrain'][r,c])<.85
    q['status'][free|high|~consistent]=0
    # Limit mismatch to actual old surface at patch boundaries.
    hi=nd.maximum_filter(np.where(f['domain'],floor,-np.inf),3)
    lo=nd.minimum_filter(np.where(f['domain'],floor,np.inf),3)
    edge=np.maximum(hi[r,c]-q['pred'],q['pred']-lo[r,c])
    q['status'][edge>.34]=0
    q['status'][(edge>.17)&(q['status']==2)]=3
    q.update(free=free,high=high,edge=edge,consistent=consistent,r=r,c=c)
    return q
