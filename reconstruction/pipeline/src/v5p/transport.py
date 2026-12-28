"""Rigid seating using separate fits and audit rings. Never smooth a measured road to a car."""
from basis import *
from align import eval_height
from seat import corners
from objects import raster
from cars import rot

LIB=P/'assets/vehicles'
CHOICES=load(LIB/'library.json')['choices']
def footprint(c,R,kind):
    uv=np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*.5*np.array(CHOICES[kind]['span'][:2])
    return sh.Polygon(uv@R[:2,:2].T+c)

def pavement(a,c):
    # Local measurements under 2.6 m, plus outer observations beyond 8.5 m.
    # No model-selection feedback from the 3 to 8 m check ring.
    X,Y=np.floor(c*2).astype(int);H,W=a['h'].shape
    y,x=np.mgrid[max(Y-25,0):min(H,Y+26),max(X-25,0):min(W,X+26)]
    xy=np.stack([x*.5+.25,y*.5+.25],2)-c
    r=np.linalg.norm(xy,axis=2)
    use=(a['src'][y,x]==1)&(a['cls'][y,x]==2)
    use&=((r>1.5)&(r<2.6))|((r>8.5)&(r<12))
    if use.sum()<20:return None
    x0=xy[use];A=np.c_[x0,np.ones(len(x0))];Z=a['h'][y[use],x[use]]
    wt=1/(4.+r[use]**2)
    w=wt.copy()
    for _ in range(5):
        model=np.linalg.lstsq(A*w[:,None]**.5,Z*w**.5,rcond=None)[0]
        err=abs(A@model-Z)
        w=wt*np.minimum(1,.12/np.maximum(.001,err))
    good=err<.21
    if good.sum()<16 or np.linalg.norm(model[:2])>.12:return None
    phi=np.sort(np.arctan2(A[good,0],A[good,1]))
    if np.diff(np.r_[phi,phi[0]+np.pi*2]).max()>np.pi:return None
    return model

def transform(U,slope):
    X=np.c_[U,np.sum(U*slope,axis=1)]
    X/=np.linalg.norm(X,axis=1,keepdims=True)
    Z=np.c_[-slope,np.ones(len(U))];Z/=np.linalg.norm(Z,axis=1,keepdims=True)
    return np.stack([X,np.cross(Z,X),Z],axis=2)

def candidate(q,orig,terrain,z):
    c=np.array(q['center']);kind=q['template'];p=np.load(LIB/(kind+'.npz'))['contacts']
    prior=pavement(terrain,orig[0])
    if prior is None:return
    raw_angle=orig[1];R=np.array(q['R'])
    # Increasing the local grade artificially to fit one tyre would distort the entire car.
    # Test a family of regularized gradients and a bounded translation relative to the
    # original multi-camera estimate. Test both diagonals Blender could choose.
    offsets=np.array([[x,y] for x in range(-6,7) for y in range(-6,7) if x*x+y*y<=36])*.04
    angle=np.radians(raw_angle+np.repeat([0.,2.,-2.,4.,-4.],len(offsets)))
    U=np.stack([np.cos(angle),np.sin(angle)],1)
    V=np.stack([-np.sin(angle),np.cos(angle)],1)
    pos=orig[0]+np.tile(offsets,(5,1))
    P0=p[None,:,0,None]*U[:,None]+p[None,:,1,None]*V[:,None]
    left,right,ok=eval_height(terrain,z,pos[:,None]+P0)
    M=np.concatenate([P0,np.ones((*P0.shape[:2],1))],2)
    slope=np.einsum('ijk,ik->ij',np.linalg.pinv(M),(left+right)*.5)[:,:2]
    slope*=np.minimum(1,.17/np.maximum(.001,np.linalg.norm(slope,axis=1,keepdims=True)))
    steps=np.arange(0,1.01,.125)
    slopes=(steps[:,None,None]*slope[None]+(1.-steps[:,None,None])*prior[None,None,:2]).reshape(-1,2)
    ang=np.tile(angle,len(steps));T=transform(np.tile(U,(len(steps),1)),slopes)
    pos=np.tile(pos,(len(steps),1))
    corner=p[None]@T.transpose(0,2,1)
    xy=pos[:,None]+corner[:,:,:2]
    a,b,ok=eval_height(terrain,z,xy)
    d=np.stack([a,b])-corner[:,:,2]
    MN=d.min(axis=(0,2));MX=d.max(axis=(0,2));h=(MX+MN)*.5
    err=(MX-MN)*.5
    grade=prior[2]+(pos-orig[0])@prior[:2]
    slope_diff=np.linalg.norm(slopes-prior[:2],axis=1)
    shift=np.linalg.norm(pos-orig[0],axis=1)
    score=1.65*slope_diff+.47*np.minimum(abs(h-grade),.45)+.55*err+.12*shift+.26*abs(ang-np.radians(raw_angle))
    now=p@R.T+np.r_[c,q['bottom']]
    low,hi,priorok=eval_height(terrain,z,now[None,:,:2])
    ref=max(abs(np.stack([low,hi])-now[:,2]).ravel())
    slope0=-R[:2,2]/R[2,2]
    before=1.65*np.linalg.norm(slope0-prior[:2])+.47*min(abs(q['bottom']-prior[2]-np.dot(c-orig[0],prior[:2])),.45)+.55*ref+.12*np.linalg.norm(c-orig[0])+.26*abs(np.radians(q['yaw']-raw_angle))
    eligible=ok&(score<before-.01)&(err<.118)&(abs(h-q['bottom'])<.30)&(slope_diff<np.linalg.norm(slope0-prior[:2])-.005)
    for i in np.argsort(np.where(eligible,score,np.inf)):
        if not eligible[i]:break
        yield dict(center=pos[i],R=T[i],yaw=np.degrees(ang[i]),bottom=h[i],high=err[i],slope=slopes[i],target=prior,original=slope0,
                   wheel_source=terrain['src'][tuple(np.floor(xy[i]*2).astype(int).T[::-1])],residual=corner[i,:,2]+h[i]-(a[i]+b[i])*.5)

def ring(a,arr):
    measured=(a['src']==1)&(a['cls']==2)
    coords=cellxy(measured,np.zeros(2));tree=cKDTree(coords)
    check={}
    for q in arr:
        if q['status']=='candidate':continue
        c=np.array(q['center']);R=np.array(q['R'])
        ids=np.array(tree.query_ball_point(c,8.),int)
        ids=ids[np.linalg.norm(coords[ids]-c,axis=1)>=3.]
        d=coords[ids]-c;phi=np.arctan2(d[:,0],d[:,1])
        if len(d)<12 or len(np.unique(np.floor((phi+np.pi)*4/np.pi)))<4:
            check[q['id']]=None;continue
        check[q['id']]=float(np.median(a['h'][measured][ids]+d@(R[:2,2]/R[2,2])-q['bottom']))
    return check

def reseat(s,a,built):
    src=baseline(s);out=target(s);z=corners(a)
    inv=load(src/'vehicles.json');changes={q['id']:q for q in load(src/'rigid.json')}
    polys=[footprint(np.array(q['center']),np.array(q['R']),q['template']) for q in inv]
    pre=ring(a,inv);records=[]
    for i,q in enumerate(inv):
        if q['status']=='candidate':continue
        original=changes.get(q['id'],{})
        c=np.array(q['center'])-np.array(original.get('delta',[0.,0.]))
        base_yaw=q['yaw']-original.get('angle',0.)
        for t in candidate(q,(c,base_yaw),a,z):
            poly=footprint(t['center'],t['R'],q['template'])
            if any(j!=i and x.intersects(poly) and x.intersection(poly).area>.02 for j,x in enumerate(polys)):continue
            if (raster(poly,built.shape)&(built|(a['w']>0))).any():continue
            polys[i]=poly
            rec={k:t[k] for k in ['high','target','original','slope']}
            rec.update(id=q['id'],shift=t['center']-c,angle=t['yaw']-base_yaw,dh=t['bottom']-q['bottom'])
            q['top']+=rec['dh']
            for key in ['center','R','bottom','yaw','wheel_source','residual']:q[key]=t[key]
            records.append(rec);break
    post=ring(a,inv)
    accepted={r['id']:r['high'] for r in records}
    wheel_limit=CFG['road']['contact_m']
    for q in inv:
        if q['status']=='candidate':continue
        q['review']=[v for v in q['review'] if v!='temporary support']
        # A small point residual cannot clear a prior warning on its own.
        # Only an accepted placement has a fresh worst-case check of both diagonals.
        residual=np.asarray(q.get('residual'),float)
        ok=residual.shape==(4,) and np.all(np.abs(residual)<=wheel_limit)
        if q['id'] in accepted:
            ok=ok and 0<=accepted[q['id']]<=wheel_limit
            if ok:q['review']=[v for v in q['review'] if v!='wheel height']
        if not ok and 'wheel height' not in q['review']:q['review'].append('wheel height')
        if not np.isin(q['wheel_source'],[1,2]).all():q['review'].append('temporary support')
        if post[q['id']] is None or abs(post[q['id']])>.2:q['review'].append('road height unverified')
        if q['review']:q['status']='review'
    def stats(d):
        v=np.array([abs(x) for x in d.values() if x is not None])
        return dict(n=len(v),over=int((v>.2).sum()),err=quant(v))
    save(out/'settlement.json',dict(before=pre,after=post,before_stats=stats(pre),after_stats=stats(post),changes=records))
    save(out/'vehicles.pose.json',inv)
    print(s,'rigid',len(records),stats(pre),stats(post),flush=True)
    return inv

if __name__=='__main__':
    for s in get_sites():
        a=dict(np.load(baseline(s)/'land.npz'));built=np.load(baseline(s)/'built.npy')
        reseat(s,a,built)
