"""Remove collinear diagonals in export copies of shared prototypes without dropping faces."""
from clockwork import *
from common import Scene,decode,groupfile
from forms import ExtendedCatalog as Catalog
def safe_faces(v,f):
    v=np.asarray(v,dtype='f8')
    f=np.asarray(f,dtype='i4').copy()
    x=v[f]
    e=np.linalg.norm(x-np.roll(x,-1,axis=1),axis=2)
    area=np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1)
    changed=[]
    for i in np.where(area<=1e-6*e.max(1))[0]:
        a,b,c=np.roll(f[i],-e[i].argmax())
        j,k=np.nonzero((f==b)&(np.roll(f,-1,1)==a))
        assert len(j)==1
        j=int(j[0]);d=f[j,(k[0]+2)%3]
        assert len(set([a,b,c,d]))==4 and not np.any(np.isin(f,[c,d]).sum(1)==2)
        y=np.array([[a,d,c],[c,d,b]],'i4')
        new=v[y];norm=np.cross(new[:,1]-new[:,0],new[:,2]-new[:,0])
        assert np.dot(norm[0],norm[1])>0 and np.min(np.linalg.norm(norm,axis=1))>1e-6
        assert abs(np.linalg.norm(norm,axis=1).sum()-area[i]-area[j])<1e-6
        f[[i,j]]=y
        changed.append([int(i),int(j)])
    return f,changed
def apply(s):
    library=Catalog(s);tri={};log={}
    out=[]
    for t,v,f,p in decode(s,'vehicles'):
        u=t['kind']
        if u not in tri:
            m=library.models[u];tri[u],log[u]=safe_faces(m['v'],m['f'])
        t={k:a for k,a in t.items() if k not in ('v0','f0','nv','nf')}
        assert len(f)==len(tri[u])
        out.append((t,v,tri[u],p))
    groupfile(s,'vehicles',out)
    np.savez(s.work/'template-faces.npz',**tri)
    dump(s.work/'face-repair.json',log)
    print('prototype diagonal flips',log)
if __name__=='__main__':apply(Scene())
