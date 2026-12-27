"""Robust axis-aligned *roof face* partition. Creates no new building identities.
The cut locations and plane parameters come from training cells alone. A bounded
complexity budget and support on both sides limit isolated residual peaks.
"""
from foundation import *
from rhythm import local,back
from roofplanes import normalized
import structure
def fit_plane(uv,z):
    m=uv.mean(0);A=uv-m
    w=np.ones(len(z));a=np.median(z);p=np.zeros(2)
    for tol in (.32,.20,.11,.075,.06):
        g=w@A/w.sum();b=w@z/w.sum()
        B=A-g
        p=np.linalg.solve((B.T*w)@B+np.eye(2)*.33,(B.T*w)@(z-b))
        p=p/max(np.linalg.norm(p)/.83,1.)
        a=np.median(z-A@p)
        err=abs(z-A@p-a)
        w=1./np.sqrt(1+(err/tol)**2)
    return np.r_[p,a-p@m],float(np.minimum(np.sqrt(.035**2+err**2)-.035,.75).sum())
def cuts(uv,z,axis):
    # Prefix normal equations for ranking candidate splits only. All final
    # slopes are robustly refitted and tested on their actual training support.
    ix=np.argsort(uv[:,axis],kind='stable');p=uv[ix]
    pos=np.arange(1,len(ix));gap=np.diff(p[:,axis])
    ok=(gap>.00005)&(pos>=14)&(pos<=len(ix)-14)&(gap<1.4)
    ok&=(p[1:,axis]>p[0,axis]+.39)&(p[:-1,axis]<p[-1,axis]-.39)
    h=pos[ok]
    if not len(h):return []
    v=z[ix];v=np.clip(v,np.quantile(v,.025)-.3,np.quantile(v,.975)+.3)
    A=np.c_[p-p.mean(0),np.ones(len(p)),v-v.mean()]
    stats=np.cumsum(A[:,:,None]*A[:,None,:],axis=0)
    def err(X):
        coef=np.linalg.solve(X[:,:3,:3]+np.diag([.3,.3,1e-6]),X[:,:3,3,None])[:,:,0]
        return X[:,3,3]-(coef*X[:,:3,3]).sum(1)
    score=err(stats[h-1])+err(stats[-1]-stats[h-1])
    x=(p[h,axis]+p[h-1,axis])/2
    retained=[]
    for j in np.argsort(score):
        if all(abs(x[j]-r)>.29 for r in retained):retained.append(x[j])
        if len(retained)==5:break
    return retained
def split(uv,z,limit=7):
    extent=np.ptp(uv,axis=0)
    def leaf(q,lo,hi,depth):
        a,b=fit_plane(uv[q],z[q])
        return dict(q=q,lo=lo.copy(),hi=hi.copy(),depth=depth,p=a,loss=b)
    cells=[leaf(np.arange(len(z)),np.full(2,-5.),extent+20.,0)]
    # Bounds extend past all vertices even for heavily clipped observations.
    cells[0]['hi'][:]=uv.max(0)+15.
    def next_cut(node):
        q=node['q'];depth=node['depth'];u=uv[q];v=z[q]
        if depth>=limit or len(q)<32 or node['loss']<1.7:return None
        best=0.;out=None
        for axis in (0,1):
            for cut in cuts(u,v,axis):
                sides=u[:,axis]<cut
                ll=node['lo'].copy();hh=node['hi'].copy();ll[axis]=cut;hh[axis]=cut
                if max(np.ptp(u[sides],axis=0))<1. or max(np.ptp(u[~sides],axis=0))<1.:continue
                if any(np.ptp(x,axis=0).min()<.29 for x in [u[sides],u[~sides]]):continue
                x=leaf(q[sides],node['lo'],hh,depth+1);y=leaf(q[~sides],ll,node['hi'],depth+1)
                gain=node['loss']-x['loss']-y['loss']
                length=max(0,min(u[sides,1-axis].max(),u[~sides,1-axis].max())-max(u[sides,1-axis].min(),u[~sides,1-axis].min()))
                score=gain-(1.23+.095*length+.075*depth)
                if score>best and gain>.045*node['loss']:
                    best=score;out=(score,x,y)
        return out
    for _ in range(min(18,1+len(z)//65)):
        for r in cells:
            if 'next' not in r:r['next']=next_cut(r)
        j=max(range(len(cells)),key=lambda i:cells[i]['next'][0] if cells[i]['next'] else 0.)
        pair=cells[j]['next']
        if not pair:break
        cells[j:j+1]=pair[1:]
    return cells
def make_cells(t,X):
    uv=local(t,X);z=X[:,2];cells=split(uv,z)
    for q in cells:
        q['hi'][q['hi']>uv.max(0)+5.]=np.array(t['extent'])[q['hi']>uv.max(0)+5.]+5.
    score=sum(x['loss']for x in cells)+1.85*len(cells)
    return score,t,cells
def axes_from_pairs(X):
    from scipy.spatial import cKDTree
    xy=X[:,:2]
    d,j=cKDTree(xy).query(xy,k=10)
    U=X[j]-X[:,None,:]
    b=U[:,:,:2];m=np.einsum('nji,njk->nik',b,b)+np.eye(2)[None]*.01
    g=np.linalg.solve(m,np.einsum('nji,nj->ni',b,U[:,:,2])[:,:,None])[:,:,0]
    length=np.linalg.norm(g,axis=1);angle=np.arctan2(g[:,1],g[:,0])
    w=np.clip(length-.15,0,.60)
    val=np.sum(w*np.exp(4j*angle))
    if w.sum()<5 or abs(val)<.23*w.sum():return None
    a=np.angle(val)*.25
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
class PlaneTree:
    def __init__(self,P,X,R):
        axes0=[np.array(R['T']['R'])]
        for rot in [axes(P),axes_from_pairs(X)]:
            if rot is None:continue
            if max(np.max(abs(M.T@rot))for M in axes0)>.9985:continue
            axes0.append(rot)
        trials=[make_cells(normalized(P,U),X)for U in axes0]
        score,t,cells=min(trials,key=lambda x:x[0])
        self.r=dict(kind='axis_intersections',T=t,source='inferred',count=len(cells),proposals=[(s,len(v))for s,u,v in trials])
        self.T=t;self.cells=cells;self.planes=np.stack([c['p']for c in cells])
        self.rects=np.array([np.r_[c['lo'],c['hi']]for c in cells])
        self.r.update(planes=self.planes,bounds=self.rects,support=[len(x['q'])for x in cells],score=score,rule='observed training cells only')
        # GEOS needs every T junction represented by a vertex on both sides.
        lines=[sh.box(*a).exterior for a in self.rects]
        net=sh.node(sh.MultiLineString(lines));parcels=sh.get_parts(sh.polygonize(sh.get_parts(net)))
        p=sh.get_coordinates(sh.point_on_surface(parcels));j=self.labels(p)
        need(len(np.unique(j))==len(self.planes)==len(parcels),'uncovered rectangle')
        self.polys=parcels[j.argsort()]
    def labels(self,uv):
        i=np.full(len(uv),-1,int)
        for j,(a,b,c,d)in enumerate(self.rects):
            i[(uv[:,0]>=a)&(uv[:,1]>=b)&(uv[:,0]<=c)&(uv[:,1]<=d)]=j
        need(np.all(i>=0),'out of domain')
        return i
    def __call__(self,xy):
        u=local(self.T,xy)
        return np.sum(np.c_[u,np.ones(len(u))]*self.planes[self.labels(u)],axis=1)
