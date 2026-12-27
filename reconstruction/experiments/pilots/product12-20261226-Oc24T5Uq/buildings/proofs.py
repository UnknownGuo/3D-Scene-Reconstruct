"""Exact-predicate surface intersections, point/triangle distances and projected depths."""
from coarse import *
import ctypes as ct
VID=ct.c_void_p;INT=ct.c_int
lib=ct.CDLL(str(M/'spatial.so'));lib.selfcheck.argtypes=[INT,INT,VID,VID,VID];lib.selfcheck.restype=INT
lib.closest.argtypes=[INT,INT,VID,VID,INT,VID,VID,VID,VID];lib.closest.restype=INT
raster=ct.CDLL(str(L/'depth.so')).raster
raster.argtypes=[INT]*3+[VID]*4;raster.restype=None
def mesh_args(v,f):
    points=np.ascontiguousarray(v,'f8');faces=np.ascontiguousarray(f,'i4')
    need(f.shape[1]==3 and v.shape[1]==3 and len(f)>0 and f.min()>=0 and f.max()<len(v)and np.isfinite(v).all(),'mesh data')
    return points,faces
def selfcheck(v,f):
    p,h=mesh_args(v,f);ids=np.empty(2,'i4')
    n=lib.selfcheck(len(v),len(f),p.ctypes.data,h.ctypes.data,ids.ctypes.data)
    return int(n),ids.tolist()if n>0 else None
def near(v,f,X):
    p,h=mesh_args(v,f);x=np.ascontiguousarray(X,'f8')
    need(x.ndim==2 and x.shape[1]==3 and np.isfinite(x).all(),'samples')
    ids=np.empty(len(x),'i4');q=np.empty_like(x);d=np.empty(len(x),'f8')
    flag=lib.closest(len(v),len(f),p.ctypes.data,h.ctypes.data,len(x),x.ctypes.data,ids.ctypes.data,q.ctypes.data,d.ctypes.data)
    need(flag==0,('exact closest',flag))
    return ids,q,d
def depth_uv(uv,z,f,w,h):
    x=np.ascontiguousarray(np.c_[uv,z],dtype='f8');a=np.ascontiguousarray(f,'i4')
    y=np.full((h,w),np.inf,'f4');ix=np.full((h,w),-1,'i4')
    raster(w,h,len(f),*[q.ctypes.data for q in (x,a,y,ix)])
    return y,ix
def proj(x,c):
    a=((x-c['C'])@np.array(c['R']).T)@np.array(c['K']).T
    return a[:,:2]/np.maximum(a[:,2:],.01)-.5,a[:,2]
def spot_test(root,dst):
    out=[]
    for s in SITES:
        for p in sorted((root/s).glob('*.npz')):
            q=read(p);v=q['v'];f=q['f']
            a,i=selfcheck(v,f);b,j=selfcheck(v.astype('f4').astype('f8'),f)
            if a or b:print(s,q['oid'],a,i,b,j)
            out.append(dict(site=s,id=q['oid'],f64=a,f32=b,i=i,j=j))
    save(dst,out)
    print('counts',len(out),sum(bool(x['f64']or x['f32'])for x in out))
if __name__=='__main__':spot_test(M/sys.argv[1],M/sys.argv[2])
