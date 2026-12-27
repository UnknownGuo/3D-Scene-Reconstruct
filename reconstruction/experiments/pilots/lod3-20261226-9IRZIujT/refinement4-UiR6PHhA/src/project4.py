"""Image-space fit utilities. Identical first-hit rays on the visible display meshes."""
from registry4 import *
import pixelcheck
from measure_refined import primitive,demote,equipment_risk
from physical4 import shape
from functools import lru_cache
from deck4 import change
from reveal4 import apply_reveals
from bases4 import base
@lru_cache(maxsize=2)
def primitive_faces(name):return primitive(name)[1]
def make(h,objs):
    vs=[h['v']];fs=[h['f']];ids=[np.full(len(h['f']),-1,'i')];off=len(h['v'])
    for i,o in enumerate(objs):
        for p in o['parts']:
            rot=np.asarray(p['rotation'])
            if p['shape']=='mesh':
                faces=np.asarray(p['triangles']);pts=np.asarray(p['vertices'])@rot.T+p['pos']
            else:
                points=shape(p['shape']);faces=primitive_faces(p['shape'])
                pts=(points*p['size'])@rot.T+p['pos']
            vs.append(pts);fs.append(faces+off);ids.append(np.full(len(faces),i,'i'));off+=len(pts)
    return np.vstack(vs),np.vstack(fs).astype('i'),np.concatenate(ids)
def render(cam,scene):
    v,f,labels=scene;z,faces=pixelcheck.render(cam,v,f)
    return z,np.where(faces>=0,labels[faces],-1)
def altered(first,second,tol=.0015):
    have=np.isfinite(first);other=np.isfinite(second)
    with np.errstate(invalid='ignore'):
        return (have^other)|(have&other&(np.abs(first-second)>tol))
def hits(z):return (z>0)&np.isfinite(z)
def err(z,depth):
    return np.where(np.isfinite(z),np.minimum(2.,abs(z-depth)),2.)
def loss(x):
    return x+.25*(x>.30)
def summarise(a,b):
    if not len(a):return dict(pixels=0)
    return dict(pixels=len(a),before30=np.mean(a<=.30),after30=np.mean(b<=.30),preMAE2=np.mean(a),postMAE2=np.mean(b))
class Sums:
    """Exact per-group denominators; empty views do not count as zeros."""
    def __init__(self,n,k):
        self.n=n;self.k=k
        self.pix=np.zeros(n,dtype='i8');self.views=np.zeros(n,int)
        self.near=np.zeros((n,k),dtype='i8');self.err=np.zeros((n,k))
    def add(self,id,arrays):
        assert len(arrays)==self.k
        a=np.bincount(id,minlength=self.n);self.pix+=a;self.views+=(a>0)
        for j,d in enumerate(arrays):
            self.near[:,j]+=np.bincount(id[d<=.30],minlength=self.n)
            self.err[:,j]+=np.bincount(id,weights=np.minimum(2.,d),minlength=self.n)
    def row(self,i,left=0,right=1):
        n=int(self.pix[i])
        if not n:return dict(pixels=0,views=0)
        return dict(pixels=n,views=int(self.views[i]),before30=self.near[i,left]/n,after30=self.near[i,right]/n,preMAE2=self.err[i,left]/n,postMAE2=self.err[i,right]/n)
    def measures(self,i):
        n=int(self.pix[i]);t=dict(pixels=n,views=int(self.views[i]))
        if n:t.update(near_counts=self.near[i],sum_abs2=self.err[i],within30=self.near[i]/n,mae2=self.err[i]/n,cost=self.cost(i)/n)
        return t
    def cost(self,i):return self.err[i]+.25*(self.pix[i]-self.near[i])
def final_host(h,deck,objects):
    return apply_reveals(change(h,deck),objects)
def read_scene(k,res):
    h=base(k);objects=[o for o in res['objects'] if o['active']]
    g,switch=final_host(h,res['deck'],objects)
    return h,g,objects
def validate_object(o):
    need(o['parts']and 'frame_ids'in o['evidence'],'malformed')
    rot=np.asarray([p['rotation']for p in o['parts']])
    need(np.isfinite(rot).all()and np.allclose(rot.transpose(0,2,1)@rot,np.eye(3),atol=1.e-6)and np.all(np.linalg.det(rot)>.99999),'invalid basis')
    xyz=np.array([p['pos']for p in o['parts']]);size=np.array([p['size']for p in o['parts']])
    need(np.isfinite(xyz).all()and np.isfinite(size).all()and np.min(size)>0,'size/position')
    need(all(p['source']=='inferred'and p['basis']in ('prior','image_fit')for p in o['parts']),'unknown basis')
