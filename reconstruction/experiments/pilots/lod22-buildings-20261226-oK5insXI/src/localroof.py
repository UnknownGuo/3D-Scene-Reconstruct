"""Secondary geometry for spatially coherent departures from a single roof.
All estimates are trained inside the current fold. No per-building annotation is used.
"""
from foundation import *
import hipset,structure
from scipy.spatial import Delaunay,cKDTree
from scipy.interpolate import LinearNDInterpolator
from roofplanes import cost
from rhythm import local,back
from meshcraft import Shell,wall_parts,solid,snap_roof,edges
from plane_mesh import join_perimeter
def select(P,X,base):
    err=structure.predict(base,X)-X[:,2]
    note=dict(initial=base['kind'],original_loss=cost(err))
    try:
        test=hipset.learn(P,X)
        z=hipset.predict(test,X);val=cost(z-X[:,2])
        note.update(wing_loss=val,components=len(test['wings']))
        if val+.005<cost(err) and np.min(test['wing_support'])>=15:
            return test,note
    except ValueError as e:note['hip_reject']=str(e)
    return base,note
class Function:
    def __init__(self,R,X):
        self.r=R;self.hip=R['kind']=='compound_hip'
        self.pred=hipset.predict if self.hip else structure.predict
        self.X=X;self.tree=cKDTree(X[:,:2])
        self.err=X[:,2]-self.pred(R,X)
        self.mesh=Delaunay(X[:,:2]);self.interp=LinearNDInterpolator(self.mesh,self.err)
    def __call__(self,xy,return_support=False):
        xy=np.ascontiguousarray(xy[:,:2],float)
        # The local correction uses adjoining observations only. A robust interpolation
        # follows coherent steps; uncertain wide gaps do not inherit a distant anomaly.
        d,ix=self.tree.query(xy,k=12)
        h=self.pred(self.r,xy)
        e=self.err[ix];q=self.interp(xy)
        r=d[:,0]
        w=np.exp(-3.5*(d*d-r[:,None]**2))/(d+.10)
        med=np.median(e[:,:7],axis=1)
        mad=np.median(abs(e[:,:7]-med[:,None]),axis=1)
        w/=np.sqrt(1+((e-med[:,None])/(.15+mad[:,None]))**2)
        mean=(w*e).sum(1)/w.sum(1)
        # Avoid interpolation across triangles spanning different roof areas.
        j=self.mesh.find_simplex(xy)
        vert=self.X[self.mesh.simplices[j],:2]
        wide=np.max(np.linalg.norm(vert-xy[:,None],axis=2),axis=1)
        a=np.where((j>=0)&(wide<1.65),.64,0.)
        e=mean+a*(np.nan_to_num(q)-mean)
        weight=np.clip((1.6-r)/.8,0.,1.)
        # Suppress scatter on planes already supported at the nominal noise level.
        corr=weight*e*np.clip((abs(e)-.032)/.095,0.,1.)
        z=h+corr
        if return_support:return z,r,corr
        return z
    def labels(self,x):
        if self.hip:
            zz=hipset.all_z(self.r,x);wing=zz.argmax(1)
            heights=hipset.surface(self.r['planes'],x)
            side=np.column_stack([heights[:,a].argmin(1)for a in self.r['wings']])[np.arange(len(x)),wing]
            return 10+wing*4+side
        return 10+structure.planes(self.r,x).argmin(1)
def sample_grid(P,T,step):
    w,h=T['extent']
    u,v=np.meshgrid(np.arange(.5*step,w,step),np.arange(.5*step,h,step))
    xy=back(T,np.c_[u.ravel(),v.ravel()])
    return xy[sh.contains_xy(P.buffer(-.12),*xy.T)]
def simplify(P,T,field,tolerance=.10):
    # Recover a constrained triangulation with a fixed exterior. Insert additional
    # samples only at places where an interior plane misses the supported profile.
    border=np.array(sh.segmentize(P.exterior,.44).coords[:-1],dtype='f').astype(float)
    def orient(border):
        return border if sh.Polygon(border).exterior.is_ccw else border[::-1]
    border=orient(border)
    detail=sample_grid(P,T,.20)
    need(len(detail)>4,'no supported roof interior')
    heights,dist,corr=field(detail,True)
    keep=np.zeros(len(detail),bool)
    uv=np.round(local(T,detail)/.20-.5).astype('i')
    keep[(uv[:,0]%7==3)&(uv[:,1]%7==3)]=True
    boundary_z=field(border)
    for cycle in range(10):
        points=np.vstack([border,detail[keep].astype('f').astype(float)])
        values=np.r_[boundary_z,heights[keep]]
        D=Delaunay(points)
        F=D.simplices;f=F[sh.contains_xy(sh.Polygon(border),*points[F].mean(1).T)]
        ring=edges(f);a=np.arange(len(border))
        missing=set(zip(a,np.roll(a,-1)))-set(map(tuple,ring))
        if missing:
            # Recover only missing constraint edges by exact subdivision, without
            # altering any original seam coordinate.
            mid=[i for i,j in missing]
            new=[];count=0
            for i in a:
                new.append(border[i])
                if i in mid:
                    pt=((border[i]+border[(i+1)%len(a)])*.5).astype('f').astype(float)
                    if min(np.linalg.norm(pt-border[[i,(i+1)%len(a)]],axis=1))>.00008:
                        new.append(pt);count+=1
            need(count>0,'unrecoverable perimeter edge')
            border=np.array(new);boundary_z=field(border)
            continue
        need(len(ring)==len(border),'interior mesh crack')
        err=abs(LinearNDInterpolator(D,values)(detail)-heights)
        need(np.all(np.isfinite(err)),'missing local roof estimate')
        err[keep]=0
        if np.max(err)<tolerance or cycle>=8:break
        idx=np.flatnonzero(err>tolerance)
        cell=max(1,4-cycle)
        groups=(uv[idx]//cell)@[1,1000000]
        order=np.lexsort((-err[idx],groups))
        first=order[np.r_[True,np.diff(groups[order])!=0]]
        keep[idx[first]]=True
    else:raise ValueError('perimeter did not converge')
    t=points[f]
    dot=np.cross(np.c_[t[:,1]-t[:,0],np.zeros(len(f))],np.c_[t[:,2]-t[:,0],np.zeros(len(f))])[:,2]
    need(np.all(dot>2.1e-11)and len(np.unique(f))==len(points),'invalid roof triangulation')
    tag=field.labels(t.mean(1)).astype('i')
    ev=dict(sample_grid=.20,n_cells=len(detail),knots=len(points),triangles=len(f),tolerance=tolerance,
        simplification_error=stats(err),nearby=int((dist<.55).sum()),distant=int((dist>1.25).sum()),
        corrected=int((abs(corr)>.14).sum()),max_distance=float(dist.max()),unsupported_grid=detail[dist>1.25].astype('f'),
        segment_faces={int(j):int((tag==j).sum())for j in np.unique(tag)})
    return np.c_[points,values].astype('f'),f,tag,ev
def assemble(c,P,F):
    # The footprint and measured bottom never move. Do not manufacture foundation
    # geometry if the new eave is below an existing anchor.
    from meshcraft import inclined_seam
    R=F.r;provisional=np.min(F(sh.get_coordinates(sh.segmentize(P,.18))))-.17
    walls,W=wall_parts(c,max(provisional,c['z0']+.50))
    Q=snap_roof(P,W)
    v,f,t,notes=simplify(Q,R['T'],F)
    base=float(v[:,2].min()-.125)
    try:walls,W=wall_parts(c,base)
    except ValueError as e:
        if str(e)!='observed floor reaches proposed eave':raise
        ring=v[np.unique(edges(f))]
        base=inclined_seam(c,Q,R,(ring[:,:2],ring[:,2]))
        walls,W=wall_parts(c,base);notes['sloped_join']=True
    S=Shell();S.put(v[f],t);join_perimeter(S,Q,W,base)
    roof=S.make();qa={k:solid(w,roof)for k,w in walls.items()}
    notes['z_min_max']=[v[:,2].min(),v[:,2].max()]
    return roof,walls,qa,notes
def continuous(F,delta=.22):
    T=F.r['T'];n,m=np.ceil(np.asarray(T['extent'])/delta).astype(int)+5
    lo=np.array(T['lo'])-2*delta;rot=np.array(T['R'])
    xy=(np.indices((m,n))[::-1].reshape(2,-1).T*delta+lo)@rot.T
    return dict(step=delta,R=rot,lo=lo,shape=(n,m),z=F(xy))
