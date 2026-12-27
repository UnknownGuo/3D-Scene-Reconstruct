"""Recover intersecting hipped wings from repeated orthogonal roof gradients.

One component is the lower envelope of four measured planes. The outside roof
is the upper envelope of the locally supported components. No object or site IDs.
"""
from foundation import *
from roofplanes import normalized,surface,cost
from rhythm import local,rotate,back
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from itertools import product
def normals(U):
    n=min(18,len(U))
    xy=U[:,:2];z=U[:,2]
    d,ix=cKDTree(xy).query(xy,k=n)
    a=np.concatenate([xy[ix]-xy[:,None],np.ones((*ix.shape,1))],2)
    b=z[ix]-z[:,None]
    r=np.linalg.solve(a.transpose(0,2,1)@a+np.eye(3)*1.e-9,a.transpose(0,2,1)@b[:,:,None]).squeeze(-1)
    residual=np.quantile(abs((a*r[:,None]).sum(-1)-b),.85,axis=1)
    return r[:,:2],residual
def train(P,X):
    m,E=normals(X);n=len(X);mag=np.linalg.norm(m,axis=1)
    keep=(E<.108)&(mag>.16)&(mag<.9)
    need(keep.sum()>.35*n,'weak roof orientation')
    g=m[keep]@axes(P)
    rot=np.mean(np.exp(4j*np.arctan2(g[:,1],g[:,0])))
    need(abs(rot)>.44,'scattered bearings')
    T=normalized(P,axes(P)@rotate(np.angle(rot)/4));u=local(T,X)
    z=X[:,2];mn=m@T['R'];groups=[];planes=[];evidence=[]
    M=np.c_[u,np.ones(len(u))]
    for a in range(2):
        for sign in (1,-1):
            use=keep&(sign*mn[:,a]>.15)&(abs(mn[:,1-a])<.11)
            need(use.sum()>=max(13,.025*n),'missing opposite pitch')
            rise=np.median(mn[use,a])
            centers=z[use]-rise*u[use,a];step=.045
            low=np.min(centers)-.5;high=np.max(centers)+.5
            hist=np.histogram(centers,bins=np.arange(low,high,step))[0]
            smooth=gaussian_filter1d(hist.astype(float),.09/step)
            hits=find_peaks(smooth,distance=int(.44/step),height=max(1.8,.008*use.sum()))[0]
            hits=hits[np.argsort(-smooth[hits])[:6]]
            found=[]
            for h in hits:
                eq=np.zeros(3);eq[a]=rise;eq[-1]=low+step*(h+.5)
                for tol in [.32,.22,.15,.11]:
                    ids=use&(abs(z-M@eq)<tol)
                    if sum(ids)<max(12,.0065*n):break
                    eq=np.linalg.lstsq(M[ids],z[ids],rcond=1.e-7)[0]
                if sum(ids)<max(12,.0065*n) or abs(eq[1-a])>.105 or not .12<sign*eq[a]<.92:continue
                if np.ptp(u[ids],axis=0).min()<1.:continue
                if any(np.median(abs(M[ids]@(planes[j]-eq)))<.16 for j in found):continue
                found.append(len(planes));planes.append(eq)
                evidence.append(dict(axis=a,sign=sign,n=int(sum(ids)),local_rmse=float(np.mean((z[ids]-M[ids]@eq)**2)**.5)))
            need(len(found),'no planar patch on one side')
            groups.append(found)
    return T,np.array(planes),groups,evidence
def learn(P,X):
    T,m,groups,support=train(P,X)
    N=len(X);pos=local(T,X);A=surface(m,pos);z=X[:,2]
    pool=[]
    for group in product(*groups):
        h=A[:,group].min(1)
        # A wing that would bury observed low points cannot be removed by later wings.
        gap=h-z;seen=abs(gap)<.17
        if seen.sum()<max(30,.025*N):continue
        if (gap>.34).sum()>.22*seen.sum():continue
        pool.append((list(group),h))
    need(pool,'no wing candidates')
    def loss(t):
        a=np.minimum(abs(t-z),.75)
        return np.sum(a+.8*np.maximum(0.,np.minimum(.7,t-z-.12)))
    Z=np.full(len(X),z.min()-2.)
    wings=[]
    for _ in range(10):
        if not pool:break
        j=min(range(len(pool)),key=lambda k:loss(np.maximum(Z,pool[k][1])))
        g,x=pool.pop(j);next_z=np.maximum(Z,x)
        if loss(Z)-loss(next_z)<max(4.,.005*N):break
        Z=next_z;wings.append(g)
    need(wings,'no reducing components')
    for i in reversed(range(len(wings))):
        keep=wings[:i]+wings[i+1:]
        if len(keep)>0:
            x=np.stack([A[:,a].min(1)for a in keep]).max(0)
            if loss(x)-loss(Z)<max(3.,.004*N):Z=x;wings=keep
    active=np.unique(wings)
    H=np.array([A[:,g].min(1)for g in wings]).T
    observed=[int(((H.argmax(1)==j)&(abs(z-Z)<.2)).sum())for j in range(len(wings))]
    # Convert local equations to the scene's measured XY coordinates.
    M=m.copy();M[:,:2]=m[:,:2]@T['R'].T;M[:,2]-=m[:,:2]@T['lo']
    result=dict(kind='compound_hip',T=T,planes=M[active],wings=np.searchsorted(active,wings),wing_support=observed,
           plane_support=[support[j]for j in active],parts=[],optional=[],levels=[],center=np.array(T['extent'])*.5,
           source='inferred',fit=stats(Z-z),bearing_confidence='paired pitches fitted on neighbouring spatial samples')
    return result
def all_z(R,xy):
    h=surface(R['planes'],xy)
    return np.column_stack([h[:,a].min(1)for a in R['wings']])
def predict(R,xy):return all_z(R,xy).max(1)
def labels(R,xy):
    h=surface(R['planes'],xy)
    idx=np.column_stack([np.array(a)[h[:,a].argmin(1)]for a in R['wings']])
    g=h[np.arange(len(xy))[:,None],idx].argmax(1)
    return idx[np.arange(len(xy)),g]
