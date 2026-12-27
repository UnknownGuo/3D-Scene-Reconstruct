"""A bounded, continuous height field comparator for the unchanged coarse-model gate.
This surface is evaluated separately from the stepped physical LoD2.2 model.
"""
from bays import *
def splat(xy,w,shape):
    ix,iy=np.floor(xy).astype(int).T
    fx,fy=(xy-np.c_[ix,iy]).T
    return sum(np.bincount((iy+j)*shape[1]+ix+i,values*w,minlength=np.prod(shape)) for i,j,values in (
        (0,0,(1-fx)*(1-fy)),(0,1,(1-fx)*fy),(1,0,fx*(1-fy)),(1,1,fx*fy)
    )).reshape(shape)
def project(z,wt,bound,n=130):
    # Primal-dual minimization of weighted squared displacement under a Euclidean slope bound.
    # Gradients at both triangles are included. No selection based on evaluation points.
    y=z.copy();v=z.copy()
    r=np.zeros_like(z[:-1,:-1]); a=r.copy();b=r.copy();c=r.copy();d=r.copy()
    tau=.24
    for _ in range(n):
        dx=np.diff(v,axis=1);dy=np.diff(v,axis=0)
        a+=tau*dx[:-1];b+=tau*dy[:,1:]
        c+=tau*dx[1:]; d+=tau*dy[:,:-1]
        for w1,w2 in ((a,b),(c,d)):
            fac=np.maximum(0.,1.-(tau*bound)/np.sqrt(w1*w1+w2*w2+1e-16))
            w1*=fac;w2*=fac
        e=y.copy()
        e[:-1,:-1]+=tau*(a+d)
        e[1:,:-1]+=tau*(c-d)
        e[:-1,1:]+=tau*(b-a)
        e[1:,1:]-=tau*(b+c)
        prev=y;y=(e+tau*wt*z)/(1.+tau*wt)
        v=y+y-prev
    return y
def envelope(P,X,R=None,step=.25,grade=.88,prior=.85,reg=.55,loops=120):
    if R is None:R=learn(P,X)
    T=R['T']
    nx,ny=np.ceil(np.array(T['extent'])/step).astype(int)+7
    q=dict(step=step,R=np.array(T['R']),lo=T['lo']-3*step,shape=(nx,ny))
    pos=(X[:,:2]@q['R']-q['lo'])/step;shape=(ny,nx)
    full=np.indices(shape)[::-1].reshape(2,-1).T
    xy=(full*step+q['lo'])@q['R'].T
    target=predict(R,P,xy).reshape(shape)
    uv=local(T,xy)
    target=rim.smooth_edge(R,*uv.T,target.ravel()).reshape(shape)
    # Near the perimeter MVS mixes the outside wall with the inside rim. Estimate a gradual spatial envelope.
    support=sh.covers(P,sh.points(xy)).reshape(shape)
    idx=distance_transform_edt(~support,return_distances=False,return_indices=True)
    target=target[tuple(idx)]
    den=gaussian_filter(splat(pos,np.ones(len(X)),shape),reg/step)
    obs=gaussian_filter(splat(pos,X[:,2],shape),reg/step)/np.maximum(den,1.e-9)
    distance=sh.distance(P.exterior,sh.points(xy)).reshape(shape)
    alpha=np.where(support&(distance>1.6),prior,.84)
    w0=den/(step**2*len(X)/P.area)
    a=alpha/(alpha+(1.-alpha)*w0+1.e-9)
    # Retain a training-derived upper and lower envelope beyond the field edge.
    raw=np.clip(target*a+obs*(1-a),X[:,2].min(),X[:,2].max())
    weights=np.clip(.38+w0*.6,.18,1.5)
    # Robust asymmetric pseudo-Huber cost downweights positive protrusions on a load-bearing envelope.
    z=raw
    for _ in range(4):
        err=raw-z
        adj=np.where(err>0,.5,1.)/np.sqrt(1.+(err/.16)**2)
        z=project(raw,weights*adj,grade*step,loops)
    q['z']=z.ravel()
    return q
from scipy.ndimage import distance_transform_edt
def legacy_check(P,case,A,train,ii,R,**cfg):
    import profiles as pr
    def solver(k,X,step):
        need(np.array_equal(X,train),'split overlap')
        return envelope(P,X,R,**cfg)
    q,a=pr.evaluate(case['target'],fold0=ii,solver=solver)
    return q,a
if __name__=='__main__':
    import time
    c,j,A=runtime();P=sh.from_geojson(c['roof']);U=A['U']
    for i in range(3):
        train=U[A['fold']!=i];R=learn(P,train);t=time.time()
        for kw in ([{},dict(prior=.92),dict(prior=.16)] if i==0 else [{}]):
            q,a=legacy_check(P,c,A,train,i,R,**kw)
            print(i,kw,round(time.time()-t,2),np.round(a['test'],4),np.round(a['slopes']['grade'],3),a['agree'],a['reject'],flush=True)
