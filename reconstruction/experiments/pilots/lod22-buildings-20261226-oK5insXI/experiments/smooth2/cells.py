from placuts import *
def lines_for(f):
    rows,steps=boundaries(f)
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
    pos=sh.get_coordinates(sh.centroid(cells))
    center=pos@f.planes[:,:2].T+f.planes[:,2]
    total=np.zeros((n,m));area=sh.area(cells)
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
    label=np.argmin(total,axis=1);ids=np.arange(m)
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
        self.polys=[sh.coverage_union_all(cells[lab==i])for i in range(len(self.planes))]
        self.labels_tree=sh.STRtree(self.polys);self.patches['cells']=len(lab)
    def raw(self,xy):
        uv=local(self.T,xy);i,j=self.labels_tree.query(sh.points(uv),predicate='covered_by')
        label=np.full(len(xy),-1);np.maximum.at(label,i,j)
        need(label.min()>=0,'outside envelope')
        h=(uv*self.planes[label,:2]).sum(1)+self.planes[label,2]
        return h,label,self.tree.query(xy[:,:2])[0]
