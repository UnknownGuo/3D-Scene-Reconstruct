"""Post-freeze geometry diagnostics, independent of review images and measured depths.
Check actual tessellation, manifold edges and volume of individual parts. For convex
metalwork use a separating-axis contact graph, and report paths to any named foot.
The tolerance applies on test axes. Neither connectivity nor small gaps certify loading.
"""
from ownership4 import read_release,read_assembly
from registry4 import *
from physical4 import vertices, primitive
from functools import lru_cache
import numpy as np

EXACT=1e-6
SEAM=.003
SEARCH=.020
def surface(v,f):
    f=np.asarray(f,int);v=np.asarray(v,float)
    if f.ndim!=2 or f.shape[1]!=3 or len(f)<4:return False,None
    edge=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    a,num=np.unique(np.sort(edge,1),axis=0,return_counts=True)
    if not (num==2).all() or len(np.unique(edge,axis=0))!=len(edge):return False,None
    t=(v-v.mean(0))[f];normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    vol=float(np.sum(normal*t[:,0])/6.)
    ok=np.isfinite(t).all() and np.linalg.norm(normal,axis=1).min()>1e-12 and vol>1.e-13
    return bool(ok),vol
@lru_cache(maxsize=2)
def reference(name):
    v,f=primitive(name);ok,volume=surface(v,f)
    need(ok,'bad primitive topology')
    return volume
class Hull:
    def __init__(self,p):
        self.name=p['name']
        self.v=vertices(p)
        self.lo=self.v.min(0);self.hi=self.v.max(0);self.kind=kind=p['shape']
        m=np.asarray(p['rotation'],float)
        proper=np.linalg.norm(m.T@m-np.eye(3))<1e-6 and np.linalg.det(m)>0.
        self.vol=None
        if kind=='mesh':
            self.closed,self.vol=surface(self.v,p['triangles'])
            self.closed=self.closed and proper
            return
        need(kind in ('box','cylinder'),'unknown primitive')
        s=np.asarray(p['size'],float);self.vol=reference(kind)*float(s.prod())
        self.closed=bool(proper and np.isfinite(self.v).all()and s.min()>0 and self.vol>1.e-13)
        if kind=='box':
            self.d=m.T;self.n=self.d
        else:
            # 24-gon flat ends and lateral faces, only half of the parallel edge pairs needed
            step=np.diff(self.v[:13],axis=0);step=step/np.linalg.norm(step,axis=1)[:,None]
            self.d=np.vstack([step,m[:,2]])
            self.n=np.vstack([np.cross(step,m[:,2]),m[:,2]])
def separation(a,b):
    cross=np.cross(a.d[:,None,:],b.d[None,:,:]).reshape(-1,3)
    le=np.linalg.norm(cross,axis=1);ok=le>1.e-9
    axes=np.vstack([a.n,b.n,cross[ok]/le[ok,None]]).T
    # Translation to the local centre reduces roundoff for georeferenced world coordinates.
    q=a.v[0];x=(a.v-q)@axes;y=(b.v-q)@axes
    return max(float((x.min(0)-y.max(0)).max()),float((y.min(0)-x.max(0)).max()))
def pairs(hulls):
    lo=np.stack([h.lo for h in hulls]);hi=np.stack([h.hi for h in hulls])
    ans=[]
    for i,h in enumerate(hulls[:-1]):
        ok=((lo[i+1:]<=h.hi+SEARCH)&(hi[i+1:]>=h.lo-SEARCH)).all(1)
        for j in np.flatnonzero(ok)+i+1:
            d=separation(h,hulls[j])
            if d<=SEARCH:ans.append((float(d),i,int(j)))
    return ans
def connected(hulls,edges,tol=SEAM):
    components=list(range(len(hulls)))
    def get(i):
        while components[i]!=i:
            components[i]=components[components[i]]
            i=components[i]
        return i
    for d,i,j in edges:
        if d<=tol:components[get(i)]=get(j)
    ids=[get(i)for i in range(len(hulls))]
    support={j for j,h in zip(ids,hulls)if h.name=='foot'}
    loose=[i for i,j in enumerate(ids) if j not in support] if support else []
    return dict(islands=len(set(ids)),loose=loose)
def inspect(o):
    hulls=[Hull(p)for p in o['parts']];ns=Counter(h.kind for h in hulls)
    bad=[i for i,h in enumerate(hulls)if not h.closed]
    feet=[i for i,h in enumerate(hulls)if h.name=='foot']
    rec=dict(id=o['id'],kind=o['kind'],parts=len(hulls),feet=len(feet),contacts=len(o.get('contacts',[])),bad=bad,primitives=ns)
    if 'mesh'in ns:
        rec['excluded']='nonconvex surfaces'
        return rec
    edges=pairs(hulls);rec['edges']=len(edges)
    for name,t in [('touch',EXACT),('seam',SEAM),('wide',SEARCH)]:
        val=connected(hulls,edges,t)
        rec[name]=dict(islands=val['islands'],loose=len(val['loose']),parts=Counter(hulls[i].name for i in val['loose']))
        if name=='seam' and val['loose']:rec['indices']=val['loose']
    return rec
def main(label):
    out,seal=read_release(label);summary=Counter();counts=defaultdict(Counter)
    rows={};shapes=Counter()
    for i,k in enumerate(seal['keys']):
        a,g,obs=read_assembly(out,seal,k)
        rows[k]=[inspect(o)for o in obs]
        if (i+1)%20==0:print(now(),i+1,'buildings',flush=True)
        for rec in rows[k]:
            shapes.update(rec['primitives'])
            for c in (summary,counts[rec['kind']]):
                c['groups']+=1;c['meshes']+=rec['parts'];c['bad']+=len(rec['bad'])
                c['feet']+=rec['feet'];c['contacts']+=rec['contacts']
                if 'excluded'in rec:
                    c['excluded']+=1;continue
                c['multi']+=int(rec['seam']['islands']>1)
                if rec['feet']:
                    c['anchored']+=1;c['anchored_parts']+=rec['parts']
                    for tag in ('touch','seam','wide'):
                        c[tag+'_loose']+=rec[tag]['loose']
                        c[tag+'_groups']+=int(rec[tag]['loose']>0)
                if rec['contacts']!=rec['feet']:c['different_support']+=1
    need(summary['groups']==sum(seal['kinds'].values()),'group drift')
    result=dict(release=digest(out/'locked.json'),summary=summary,classes=counts,shapes=shapes,rows=rows,
                axes_m=[EXACT,SEAM,SEARCH],formal=False)
    commit(D/'docs'/('contact_'+label+'.json'),result)
    print(summary,shapes,flush=True)
    for kind,c in counts.items():print(kind,c['groups'],'multi',c['multi'],'feet groups',c['anchored'],'loose',c['touch_groups'],c['seam_groups'],c['wide_groups'],'bad',c['bad'])
if __name__=='__main__':main(sys.argv[1])
