"""Bounded crossover of repeated cylinder and measured outside coping/transition panels."""
from profile import fit_repeat
from coarse import *
def profile_end(width,edge,h0,t,u):
    # Width-independent 18 cm bins, fit at most four line segments on the complete end.
    valid=(t>=0)&(t<=width);idx=np.flatnonzero(valid)
    if not len(idx):return np.array([width]),np.array([h0]),dict(status='unsupported end, inferred level')
    rows=np.rint((t[idx]-.09)/.18).astype('i');T=[];U=[]
    for j in np.unique(rows):
        sub=idx[rows==j]
        if len(sub)<12:continue
        T.append(float(np.median(t[sub])));U.append(float(np.median(u[sub])))
    if len(T)<3:return np.array([max(.2,width*.50)]),np.array([float(np.median(u[valid]))]),dict(status='sparse end, inferred median')
    tt=np.array(T);z=np.array(U)
    # Starting at valley, fit a sparse hinge basis by available surveyed knots.
    end=float(tt[-1]);outer=float(np.median(z[tt>end-.25]))
    stations=[0.,end];values=[h0,outer]
    for j in range(3):
        err=z-np.interp(tt,stations,values)
        distance=np.min(abs(tt[:,None]-np.array(stations)[None,:]),axis=1)
        open0=(distance>=.32)
        if not open0.any():break
        xi=np.argmax(abs(err)*open0)
        if abs(err[xi])<.11:break
        stations.append(tt[xi]);values.append(z[xi]);sort=np.argsort(stations)
        stations=np.array(stations)[sort].tolist();values=np.array(values)[sort].tolist()
    B=np.zeros((len(tt),len(stations)))
    for j in range(len(stations)):B[:,j]=np.interp(tt,stations,np.eye(len(stations))[j])
    y=np.asarray(values)
    for _ in range(6):
        weights=np.minimum(1.,.07/np.maximum(.0001,abs(B@y-z)))**.5
        goal=z-B[:,0]*h0
        y[1:]=np.linalg.lstsq(B[:,1:]*weights[:,None],goal*weights,rcond=None)[0]
    y[-1]=np.clip(y[-1],outer-.08,outer+.08)
    result=np.array(stations[1:])
    return result,y[1:],dict(status='sparse planar transition',sample_bins=len(tt),n=len(idx),knots=stations,z=y,med=np.median(abs(B@y-z)))
def controlled(r,x):
    R=np.array(r['T']['R']);lo=np.array(r['T']['lo'])
    s,t=(x[:,:2]@R-lo).T;W,H=r['T']['extent'];m=np.ones(len(x),bool)
    for p in r['parts']:
        a,b=p['x'];c,d=p['y']
        m&=~((s>a-.12)&(s<b+.12)&(t>c-.12)&(t<d+.12))
    spec,fun=fit_repeat(r,x[m])
    a,b=spec['valleys'][[0,-1]];xs=spec['stations'];ys=spec['profile'];k=spec['grade_axis']
    keep=(xs>=a)&(xs<=b);xs=xs[keep];ys=ys[keep]
    clear=m&(s>1.)&(s<W-1.);u=x[clear,2]-k*(s[clear]-W*.5)
    left,zl,lq=profile_end(a,a,ys[0],a-t[clear],u)
    right,zr,rq=profile_end(H-b,b,ys[-1],t[clear]-b,u)
    full=np.r_[a-left[::-1],xs,b+right];zh=np.r_[zl[::-1],ys,zr]
    spec.update(stations=full,profile=zh,fringe=[lq,rq],fit_support='exclude observed raised footprints before cylinder; sparse hinge approximation at two ends')
    def h(x):
        a,b=(x[:,:2]@R-lo).T
        return np.interp(b,full,zh)+k*(a-W*.5)
    return spec,h
