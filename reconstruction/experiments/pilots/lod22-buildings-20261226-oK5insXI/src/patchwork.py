"""Regularised compound roofs using only adjacent, similarly oriented plane patches."""
from foundation import *
from rhythm import local
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import hipset
from itertools import combinations
from collections import defaultdict

def connected(uv,ids,radius=.84):
    if len(ids)<10: return ids[:0]
    pairs=cKDTree(uv[ids]).query_pairs(radius,output_type='ndarray')
    g=coo_matrix((np.ones(len(pairs)),pairs.T),shape=(len(ids),)*2)
    n,a=connected_components(g,directed=False)
    return ids[np.bincount(a)[a]>=8]

def catalogue(R,X):
    T=R['T'];rot=np.array(T['R']);uv=local(T,X)
    N,err=hipset.normals(X);N=N@rot
    M=np.array(R['planes']);grad=M[:,:2]@rot
    init=np.column_stack([grad,M[:,2]+grad@T['lo']])
    z=X[:,2];A=np.c_[uv,np.ones(len(z))]
    # Use measured orientations of the major pitches to search smaller dormers.
    planes=list(init)
    for axis in (0,1):
        for s in (1,-1):
            pitch=np.median(grad[s*grad[:,axis]>.12],axis=0)
            keep=(np.linalg.norm(N-pitch,axis=1)<.37)&(err<.24)
            centers=z-uv@pitch
            vote=centers[keep]
            if len(vote)<18:continue
            bins=np.arange(vote.min()-.5,vote.max()+.55,.035)
            h=np.histogram(vote,bins)[0].astype(float)
            hits=find_peaks(gaussian_filter1d(h,.055/.035),distance=8,height=1.36)[0]
            for peak in hits[np.argsort(-h[hits])]:
                center=bins[peak]+.0175
                p=np.r_[pitch,center]
                ids=connected(uv,np.flatnonzero(keep&(abs(centers-center)<.14)))
                if len(ids)<9 or min(np.ptp(uv[ids],axis=0))<.6:continue
                # Short patches have poor pitch estimates. Anchor to local roof family.
                p[-1]=np.median(centers[ids])
                for tol in (.16,.115,.085):
                    d=abs(A@p-z)
                    ok=connected(uv,np.flatnonzero(keep&(d<tol)))
                    if len(ok)<9:break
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
    q=np.arange(len(z));take=(d[q,ids]<.155)&(angle[q,ids]<.52)&(err<.26)
    groups=[connected(uv,np.flatnonzero(take&(ids==i)))for i in range(len(planes))]
    valid=np.flatnonzero([len(g)>0 for g in groups])
    return planes[valid],[groups[i]for i in valid]

class PatchField:
    def __init__(self,R,X):
        self.r=R;self.X=X;self.tree=cKDTree(X[:,:2]);self.T=R['T']
        self.planes,self.groups=catalogue(R,X)
        need(1<len(self.planes)<=60,'insufficient patches or very complex roof')
        self.uv=local(self.T,self.X)
        self.centers=[cKDTree(self.uv[g])for g in self.groups]
        self.nominal=hipset.predict
        self.patches=dict(planes=self.planes,support=[len(g)for g in self.groups])
    def __call__(self,xy,return_support=False):
        z,lab,d=self.raw(xy)
        base=self.nominal(self.r,xy)
        weight=np.clip((1.6-d)/.50,0,1)
        corr=(z-base)*weight
        h=base+corr
        return (h,self.tree.query(xy[:,:2])[0],corr) if return_support else h
    def labels(self,x):return 10+self.raw(x)[1]
def boundaries(f):
    uv=f.uv;m=f.planes
    # Adjacent empirical planes. Search continuous pitch breaks and large discontinuities.
    rows=[];steps=[]
    for i,j in combinations(range(len(m)),2):
        a=f.groups[i];b=f.groups[j]
        if np.linalg.norm(np.maximum(0,np.maximum(uv[a].min(0)-uv[b].max(0),uv[b].min(0)-uv[a].max(0))))>1.65:continue
        gap=m[i]-m[j];g=np.linalg.norm(gap[:2])
        d,B=f.centers[j].query(uv[a]);A=np.flatnonzero(d<1.62);d,B=d[A],B[A]
        if len(A)<2:continue
        d2,A2=f.centers[i].query(uv[b]);B2=np.flatnonzero(d2<1.62);d2,A2=d2[B2],A2[B2]
        if len(B2)<2:continue
        pair=np.unique(np.r_[np.c_[a[A],b[B]],np.c_[a[A2],b[B2]]],axis=0)
        x,y=uv[pair[:,0]],uv[pair[:,1]];mid=(x+y)/2
        err=mid@gap[:2]+gap[2]
        good=abs(err)<g*.80
        if g>.1 and sum(good)>=3 and np.ptp(mid[good],axis=0).max()>.28:
            rows.append((i,j,gap/g))
        high=(abs(err)>.39)&(abs(err)>g*.5)
        if high.sum()<4:continue
        steps.extend([(i,j,*p,*q,e) for p,q,e in zip(x[high],y[high],err[high])])
    return rows,np.array(steps)
def lines_for(f):
    rows,steps=boundaries(f)
    need(1<len(rows)<150,'insufficient or excessive break lines')
    lines=[g for i,j,g in rows]
    if len(steps):
        xy=.5*(steps[:,2:4]+steps[:,4:6])
        delta=steps[:,2:4]-steps[:,4:6]
        l=np.linalg.norm(delta,axis=1)
        for a in [0,1]:
            ok=(abs(delta[:,a])>.88*l)
            x=xy[ok,a]
            if len(x)<4:continue
            bins=np.arange(-1.,f.T['extent'][a]+1.,.05)
            hist=np.histogram(x,bins,weights=1./l[ok]**2)[0]
            smooth=gaussian_filter1d(hist,.15/.05)
            for h in find_peaks(smooth,height=1.3,distance=10)[0]:
                ctr=bins[h]+.025
                local_ok=ok&(abs(xy[:,a]-ctr)<.26)
                if not local_ok.any() or np.ptp(xy[local_ok,1-a])<1.:continue
                q=np.zeros(3);q[a]=1;q[2]=-np.average(xy[local_ok,a],weights=1./l[local_ok]**3)
                lines.append(q)
    return np.array(lines)
def arrangement(f):
    eq=lines_for(f);W,H=f.T['extent'];d=3*(W+H)
    support=sh.box(-3,-3,W+3,H+3)
    ctr=-eq[:,2,None]*eq[:,:2];vec=eq[:,[1,0]]*np.array([-1,1])*d
    segs=sh.linestrings(np.stack([ctr-vec,ctr+vec],1))
    graph=sh.node(sh.MultiLineString([support.exterior,*segs]))
    cells=sh.get_parts(sh.polygonize(sh.get_parts(graph)));inside=sh.contains(support,sh.point_on_surface(cells))
    return cells[inside]
def minimise(f,cells):
    # Fit a roof label to each cell of the measured edge arrangement.
    tree=sh.STRtree(cells);a,b=tree.query(sh.points(f.uv),predicate='covered_by')
    n=len(cells);m=len(f.planes)
    need(1<n<6000 and n*m*m<3500000,'complexity guard for local patches')
    pos=sh.get_coordinates(sh.centroid(cells))
    total=np.zeros((n,m))
    values=f.uv@f.planes[:,:2].T+f.planes[:,2]
    r=abs(values-f.X[:,2,None])
    np.add.at(total,b,np.minimum(r[a],.80))
    dist=np.array([t.query(pos,k=3)[0].mean(1) for t in f.centers]).T
    q=np.bincount(b,minlength=n)
    total+=np.clip(dist-.3,0,4)**1.35*(.05*np.minimum(q,10)+.04)[:,None]
    # Geometric regulariser favours the same label, then continuous shared edges.
    # No photometric evidence is used.
    a,b=tree.query(cells,predicate='touches');e=a<b;a,b=a[e],b[e]
    p=sh.intersection(cells[a],cells[b]);l=sh.length(p);use=l>1.e-6
    a,b,p,l=[u[use]for u in [a,b,p,l]]
    xy=sh.get_coordinates(sh.centroid(p))
    heights=xy@f.planes[:,:2].T+f.planes[:,2]
    xy2=sh.get_coordinates(sh.line_interpolate_point(p,.20,normalized=True))
    h2=xy2@f.planes[:,:2].T+f.planes[:,2]
    label=np.argmin(total,axis=1)
    link=defaultdict(list)
    for j,(u,v)in enumerate(zip(a,b)):
        link[u].append((j,v));link[v].append((j,u))
    cost=(abs(heights[:,:,None]-heights[:,None,:])*.65+abs(h2[:,:,None]-h2[:,None,:])*.35)
    penalty=(np.minimum(.65,cost)*1.25+.16*(cost>.06)+.05*(1-np.eye(m)))*l[:,None,None]
    for rep in range(9):
        last=label.copy()
        for i in (range(n) if rep%2==0 else reversed(range(n))):
            if not link[i]:continue
            yy=total[i].copy()
            for j,neighbor in link[i]:yy+=penalty[j,label[neighbor]]
            label[i]=np.argmin(yy)
        if np.array_equal(label,last):break
    return label
class CellField(PatchField):
    def __init__(self,R,X):
        super().__init__(R,X)
        cells=arrangement(self);lab=minimise(self,cells)
        # Preserve disjoint supports of a common measured pitch.
        self.polys=[sh.coverage_union_all(cells[lab==i])for i in range(len(self.planes))]
        self.labels_tree=sh.STRtree(self.polys);self.patches.update(cells=len(lab),source='inferred',frame='local UV',face_code='10+index',uncertainty='Break lines and limits inferred between neighbouring fitted supports. Not surveyed edges.',areas=sh.area(self.polys))
    def raw(self,xy):
        uv=local(self.T,xy);i,j=self.labels_tree.query(sh.points(uv),predicate='covered_by')
        label=np.full(len(xy),-1);np.maximum.at(label,i,j)
        need(label.min()>=0,'outside envelope')
        h=(uv*self.planes[label,:2]).sum(1)+self.planes[label,2]
        return h,label,self.tree.query(xy[:,:2])[0]
