"""Independent secondary roof trial using only adjacent, similarly oriented plane patches."""
from foundation import *
from rhythm import local,back
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import hipset

def connected(uv,ids,radius=.76):
    if len(ids)<10: return ids[:0]
    pairs=cKDTree(uv[ids]).query_pairs(radius,output_type='ndarray')
    g=coo_matrix((np.ones(len(pairs)),pairs.T),shape=(len(ids),)*2)
    n,a=connected_components(g,directed=False)
    return ids[np.bincount(a)[a]>=10]

def catalogue(R,X):
    T=R['T'];rot=np.array(T['R']);uv=local(T,X)
    N,err=hipset.normals(X);N=N@rot
    M=np.array(R['planes']);grad=M[:,:2]@rot
    init=np.column_stack([grad,M[:,2]+grad@T['lo']])
    z=X[:,2];A=np.c_[uv,np.ones(len(z))]
    # Use measured orientations of the major pitches to search smaller dormers.
    planes=list(init);source=[]
    for axis in (0,1):
        for s in (1,-1):
            pitch=np.median(grad[s*grad[:,axis]>.12],axis=0)
            keep=(np.linalg.norm(N-pitch,axis=1)<.30)&(err<.19)
            centers=z-uv@pitch
            vote=centers[keep]
            if len(vote)<18:continue
            bins=np.arange(vote.min()-.5,vote.max()+.55,.035)
            h=np.histogram(vote,bins)[0].astype(float)
            hits=find_peaks(gaussian_filter1d(h,.055/.035),distance=8,height=1.9)[0]
            for peak in hits[np.argsort(-h[hits])]:
                center=bins[peak]+.0175
                p=np.r_[pitch,center]
                ids=connected(uv,np.flatnonzero(keep&(abs(centers-center)<.14)))
                if len(ids)<11 or min(np.ptp(uv[ids],axis=0))<.6:continue
                # Short patches have poor pitch estimates. Anchor to local roof family.
                p[-1]=np.median(centers[ids])
                for tol in (.16,.115,.085):
                    d=abs(A@p-z)
                    ok=connected(uv,np.flatnonzero(keep&(d<tol)))
                    if len(ok)<11:break
                    ids=ok
                    ctr=uv[ids].mean(0)
                    B=uv[ids]-ctr
                    v=pitch+np.linalg.solve(B.T@B+np.eye(2)*45.,B.T@(z[ids]-uv[ids]@pitch))
                    p=np.r_[v,np.median(z[ids]-uv[ids]@v)]
                if any(np.median(abs(A[ids]@(p-q)))<.16 for q in planes):continue
                planes.append(p)
    planes=np.array(planes)
    d=abs(A@planes.T-z[:,None])
    angle=np.linalg.norm(N[:,None,:]-planes[None,:,:2],axis=2)
    ids=np.argmin(d+.095*angle,axis=1)
    q=np.arange(len(z));take=(d[q,ids]<.155)&(angle[q,ids]<.46)&(err<.26)
    groups=[connected(uv,np.flatnonzero(take&(ids==i)))for i in range(len(planes))]
    valid=np.flatnonzero([len(g)>0 for g in groups])
    return planes[valid],[groups[i]for i in valid]

class PatchField:
    def __init__(self,R,X):
        self.r=R;self.X=X;self.tree=cKDTree(X[:,:2]);self.T=R['T']
        self.planes,self.groups=catalogue(R,X)
        self.uv=local(self.T,self.X)
        self.centers=[cKDTree(self.uv[g])for g in self.groups]
        self.nominal=hipset.predict
        self.patches=dict(planes=self.planes,support=[len(g)for g in self.groups])
    def raw(self,xy):
        uv=local(self.T,xy);n=len(uv)
        D=[];I=[]
        for g,t in zip(self.groups,self.centers):
            d,i=t.query(uv,k=4);D.append(d.mean(1));I.append(g[i[:,0]])
        D=np.array(D).T;I=np.array(I).T
        a,b=np.argsort(D,axis=1)[:,:2].T
        h=uv@self.planes[:,:2].T+self.planes[:,2]
        q=np.arange(n);h0=h[q,a];h1=h[q,b]
        # Respect the observed ridge/valley direction when nearby patches meet.
        gap=self.planes[a]-self.planes[b]
        def diff(x):return np.sum(gap[:,:2]*x,1)+gap[:,2]
        xx=self.uv[I[q,a]];yy=self.uv[I[q,b]]
        left=diff(xx);right=diff(yy)
        near=(D[q,b]<1.03)&(D[q,b]-D[q,a]<.8)
        ab=(left*right<0)&(left*(h0-h1)<0)&(abs(h0-h1)<.49)
        label=np.where(near&ab,b,a)
        return h[q,label],label,D[q,a]
    def __call__(self,xy,return_support=False):
        z,lab,d=self.raw(xy)
        base=self.nominal(self.r,xy)
        weight=np.clip((1.6-d)/.50,0,1)
        corr=(z-base)*weight
        h=base+corr
        return (h,self.tree.query(xy[:,:2])[0],corr) if return_support else h
    def labels(self,x):return 100+self.raw(x)[1]
