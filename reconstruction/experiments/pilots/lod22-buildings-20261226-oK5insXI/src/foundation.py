"""Common primitives. Only frozen inputs are read; derived files are always written under a new case."""
from pathlib import Path
import hashlib,json,os,sys,shutil
import numpy as np
import shapely as sh
P=Path(os.environ['UPSTREAM']).resolve()
CORE=Path(os.environ['CORE']).resolve()
ROOT=Path(__file__).resolve().parents[1]
def need(cond,why):
    if not cond: raise ValueError(str(why))
def digest(path):
    with Path(path).open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
def load(path):return json.loads(Path(path).read_text())
def clean(obj):
    if isinstance(obj,dict):return {str(k):clean(v)for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):return [clean(v) for v in obj]
    if isinstance(obj,(np.generic,np.ndarray)):return clean(obj.tolist())
    if isinstance(obj,Path):return str(obj)
    return obj
def save(path,o):Path(path).write_text(json.dumps(clean(o),ensure_ascii=False,indent=1,allow_nan=False)+'\n')
def src(s):
    p=(P/s).resolve()
    need(p.is_relative_to(P),p)
    return p
def fold(a):return (np.floor(a[:,:2]).astype('i8')@[1,2])%3
def stats(d):
    e=np.abs(d);need(np.isfinite(e).all() and len(e),'invalid evaluation set')
    return dict(n=len(e),median=np.median(e),p90=np.quantile(e,.9),p95=np.quantile(e,.95),mae=e.mean(),rmse=np.sqrt((e*e).mean()),within30=np.mean(e<=.30),within80=np.mean(e<=.80),bias=np.median(d))
def axes(poly):
    edges=np.diff(np.array(poly.minimum_rotated_rectangle.exterior.coords),axis=0)
    u=edges[np.argmax(np.linalg.norm(edges,axis=1))]
    u=u/np.linalg.norm(u)
    if u[np.argmax(abs(u))]<0:u=-u
    return np.array([[u[0],-u[1]],[u[1],u[0]]])
def world(a,m):
    m=np.array(m);return a@m[:3,:3].T+m[:3,3]
def upward(t):
    n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    return n[:,2]>1.e-6*np.linalg.norm(n,axis=1)
def roofs_at(t,x,fill=np.nan):
    # Top-most surface hit, even with overlapping component shadows.
    x=np.array(x)[:,:2]; t=np.array(t,float);t=t[upward(t)]
    polys=sh.polygons(t[:,:,:2]); i,j=sh.STRtree(polys).query(sh.points(x),predicate='intersects')
    a,b,c=t[j].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    z=a[:,2]-np.sum((x[i]-a[:,:2])*n[:,:2],axis=1)/n[:,2]
    h=np.full(len(x),-np.inf);np.maximum.at(h,i,z);h[h==-np.inf]=fill
    return h
def runtime():
    return load('case.json'),load('job.json'),np.load('samples.npz')
def open_fig():
    sys.path.append(os.environ['MATSITE'])
    import matplotlib.pyplot as plt
    return plt
