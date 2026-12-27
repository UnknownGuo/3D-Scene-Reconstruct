"""Metric physical support and conservative body conflict tests."""
from registry4 import *
from rays4 import Roof,left,length,unit
from parts import Assembly,Z,frame
from measure_refined import primitive
from functools import lru_cache
class Surface:
    def __init__(self,host):
        t=host['v'][host['f']]
        n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        keep=n[:,2]>1e-6*np.linalg.norm(n,axis=1)
        t=t[keep];self.n=n[keep]/np.linalg.norm(n[keep],axis=1)[:,None];self.o=t[:,0]
        self.tree=sh.STRtree(sh.polygons(t[:,:,:2]));self.host=host
    def sample(self,p):
        p=np.atleast_2d(p)[:,:2]
        idx,j=self.tree.query(sh.points(p),predicate='intersects')
        z=self.o[j,2]-np.sum((p[idx]-self.o[j,:2])*self.n[j,:2],axis=1)/self.n[j,2]
        best=np.full(len(p),-np.inf)
        np.maximum.at(best,idx,z)
        ids=np.full(len(p),-1,int);ok=(best[idx]==z);ids[idx[ok]]=j[ok];best[ids==-1]=np.nan
        return best,ids
    def one(self,p):
        values,i=self.sample(p)
        need(i[0]!=-1,'support outside roof')
        return values[0],self.n[i[0]]
    def __call__(self,p):return self.one(p)[0]
def worlddir(r,v):return np.r_[r.R@v,0.]
@lru_cache(maxsize=4)
def shape(shape):return primitive(shape)[0]
def vertices(p):
    if p['shape']=='mesh':return np.asarray(p['vertices'])@np.asarray(p['rotation']).T+p['pos']
    return shape(p['shape'])*p['size']@np.asarray(p['rotation']).T+p['pos']
def footprint(o):
    pts=np.vstack([vertices(p)[:,:2]for p in o['parts']if p['name']not in ('cell_grid','foot','port','tank_rim','fan_guard','louver','gasket')])
    return sh.convex_hull(sh.multipoints(pts))
def body(o):
    # Geometric footprint of each row separately preserves gaps in roof panels.
    if o['kind']=='pv_array':
        return sh.union_all([sh.convex_hull(sh.multipoints(vertices(p)[:,:2]))for p in o['parts']if p['name']=='module_rim'])
    return footprint(o)
def conflict(left,right,threshold=.025):
    if not sh.intersects(left,right):return False
    return sh.area(sh.intersection(left,right))>threshold*min(left.area,right.area)
def to_object(a,quality,code,priority):
    need(len(a.parts),'empty assembly')
    ev=a.evidence;ev.update(type_source='inferred',quality=quality)
    ev['frame_ids']=sorted(set(int(i)for i in ev['frame_ids']))
    return dict(kind=a.kind,parts=a.parts,contacts=a.contacts,evidence=ev,candidate=code,priority=priority)
class Mounted(Assembly):
    """Place load-spreading plates tangent to the supporting roof, with feet independently sized."""
    def support(self,p,ground,w=.048):
        z,n=ground.one(p)
        a=p.copy();a[2]=z
        need(n[2]>.615,'steep or vertical contact')
        need(p[2]>=z+.019,'short or inverted support')
        self.contacts.append([a,p])
        x=unit(np.array([1.,0.,-n[0]/n[2]]))
        dx=w*2.65
        self.box('foot','dark',a+n*.009,x,np.cross(n,x),dx,dx,.018,True)
        self.beam('stand','steel',a+Z*.008,p,w)
def clearance(o,surface,strict=True):
    # Sample whole solids and their ends, not just their centres. Interface parts are tested separately.
    pts=[]
    for p in o['parts']:
        k=p['name']
        if k in ('foot','stand','cell_grid','gasket','louver','fan_guard'):continue
        v=vertices(p)
        if k in ('tube','rail','brace','racking','reservoir','module_rim','casing','stack','plinth','soffit'):
            n=len(v)//2
            if len(v)>12:
                v=v[::3];n=len(v)//2
            v=np.vstack([v,*(v[:n]*d+v[n:]*(1-d)for d in [.24,.5,.76])])
        pts.append(v)
    if not pts:return 0.
    pts=np.vstack(pts);z,_=surface.sample(pts)
    good=np.isfinite(z)
    if strict:need(good.mean()>=.975,'overhang beyond supporting surface')
    need(good.any(),'no host under assembly')
    return float(np.min(pts[good,2]-z[good]))
def audit_contacts(o,surface,max_gap=.008):
    if not o.get('contacts'):return None
    points=np.array(o['contacts']);z,_=surface.sample(points[:,0]);gap=abs(points[:,0,2]-z)
    need(np.isfinite(gap).all() and gap.max()<=max_gap,'foot does not meet support')
    need(np.min(points[:,1,2]-points[:,0,2])>=-.012,'support inversion')
    return float(gap.max())
def add_vertical(a,C,U,V,w,l,top,ground):
    # Provision for a freestanding tank, not an assumption that its contents are water.
    rad=.473*min(w,l);z=max(ground(C+s*U*rad*.75+t*V*rad*.75)for s in (-1,1) for t in (-1,1))
    C=C.copy();C[2]=z+.15
    h=top-C[2]
    need(.58<h/(2*rad)<3.2 and h>.4,'upright tank shape')
    a.rod('reservoir','enamel',C,C+Z*h,rad)
    for t in (.08,.88):a.rod('tank_rim','steel',C+Z*t*h,C+Z*(t*h+.024),rad+.012,True)
    a.rod('cap','steel',C+Z*h,C+Z*(h+.055),rad*.42,True)
    a.box('plinth','steel',C-Z*.036,U,V,rad*2.12,rad*2.12,.072,True)
    for i in (-1,1):
        for j in (-1,1):a.support(C+U*i*.7*rad+V*j*.7*rad-Z*.06,ground)
    a.evidence.update(contents='unknown',axis='upright')
