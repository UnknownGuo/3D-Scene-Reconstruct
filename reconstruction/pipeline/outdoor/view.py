"""Explicit camera-centre, pixel-centre and EE north-up contracts for geometry and appearance."""
from coreio import *
import ctypes as ct
import cv2
from PIL import Image
def build():
    f = X / "zbuffer.c"
    source = fingerprint([sha(f), sha(P / "src/rc5/camera_clip.h")])
    p = X / "native" / ("zbuffer-" + source[:20] + ".so")
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        tmp=p.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['cc','-O3','-std=c11','-Wall','-Werror','-fPIC','-shared',str(f),'-lm','-o',str(tmp)],check=True)
        tmp.replace(p)
    dll=ct.CDLL(str(p));dll.fill.argtypes=[ct.c_int]*4+[ct.c_void_p]*4;dll.fill.restype=None
    dll.fill_near.argtypes = [*dll.fill.argtypes, ct.c_double]
    dll.fill_near.restype = None
    return dll
dll=build()
def raster(uvz,w,h,persp=True,*,near_z=.01):
    require(type(near_z) in (float, int) and math.isfinite(near_z) and near_z >= .01,
            "invalid near plane")
    v=np.ascontiguousarray(uvz,dtype='d')
    w,h=int(w),int(h)
    require(0<w<=8192 and 0<h<=8192 and len(v)<2**30 and v.shape[1:]==(3,3) and np.isfinite(v).all(),'invalid projection')
    z=np.full((h,w),np.inf,'f');idx=np.full((h,w),-1,'i');bc=np.zeros((h,w,2),'f')
    dll.fill_near(len(v), w, h, int(persp), v.ctypes.data, z.ctypes.data, idx.ctypes.data,
                  bc.ctypes.data, near_z)
    return z,idx,bc
def norm(x):
    return x/np.maximum(1e-12,np.linalg.norm(x,axis=-1,keepdims=True))
def normals(xyz):
    return norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]))
def flat(xyz,base=(183,174,157)):
    N=normals(xyz);L=norm(np.array([-.38,-.51,.8]))
    ambient=.64+.18*N[:,2]+.30*np.maximum(-.2,N@L)
    return np.uint8(np.clip(ambient[:,None]*base,0,255))
def camera_xyz(points,cam):
    R,t,C,K,w,h=cam
    m=points@R.T+t
    # Preserve signed projection so clipping can reconstruct the camera ray.
    # At z=0 the buffer takes the homogeneous numerator directly.
    z = m[..., 2:]
    m[..., :2] = m[..., :2] / np.where(z == 0, 1., z) * K.diagonal()[:2] + np.where(z == 0, 0., K[:2, 2])
    return m
def look(pts,angle=30,elevation=39,w=1152,h=760,pad=.08):
    a,e=np.radians([angle,elevation])
    right=np.array([np.cos(a),np.sin(a),0.]);back=np.array([np.sin(a)*np.cos(e),-np.cos(a)*np.cos(e),np.sin(e)])
    down=np.cross(right,back)
    R=np.stack([right,down,-back])
    p=pts.reshape(-1,3)@R.T;lo=p.min(0);hi=p.max(0);c=.5*(hi+lo)
    scale=(1-2*pad)/max((hi[0]-lo[0])/w,(hi[1]-lo[1])/h,1e-6)
    return R,np.array([w*.5,h*.5,2.])-np.array([c[0]*scale,c[1]*scale,lo[2]]),scale,w,h
def iso(xyz,view):
    R,o,s,w,h=view
    return (xyz@R.T)*np.array([s,s,1.])+o
def paint(xyz,cam,base=None,uv=None,atlas=None,ortho=False,bg=(239,243,246),*,near_z=.01):
    v=iso(xyz,cam) if ortho else camera_xyz(xyz,cam)
    z,idx,bc=raster(v,*cam[-2:],persp=not ortho,near_z=near_z)
    out=np.empty((*idx.shape,3),'u1');out[:]=bg
    ok=idx>=0;m=idx[ok]
    if len(m):
        color=np.broadcast_to(np.asarray(base),(len(xyz),3)) if base is not None else flat(xyz)
        out[ok]=color[m]
        if uv is not None:
            require(atlas is not None and uv.shape==(len(xyz),3,2),'texture coordinates')
            sel=ok.copy();sel[ok]=np.isfinite(uv[m]).all((1,2))
            y,x=np.where(sel)
            for start in range(0,len(y),150000):
                j=y[start:start+150000];i=x[start:start+150000]
                tri=uv[idx[j,i]];b=bc[j,i][:,:,None]
                p=tri[:,0]+((tri[:,1:]-tri[:,:1])*b).sum(1)
                out[j,i]=sample(atlas,p)
    return out,z,idx
def sample(img,p):
    require(p.ndim==2 and p.shape[1]==2,'remap xy')
    if not len(p):return np.empty((0,*img.shape[2:]),img.dtype)
    n=len(p);xy=np.zeros(((n+511)//512*512,2),'f');xy[:n]=p-.5
    return cv2.remap(img,xy.reshape(-1,512,2),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,*img.shape[2:])[:n]
def writepic(p,a,quality=95):
    path=Path(p);path.parent.mkdir(exist_ok=True,parents=True)
    Image.fromarray(np.uint8(np.clip(a,0,255))).save(path,quality=quality)
def pretty_mesh(root):
    out=root/'assembly'
    src=np.load(out/'render.npz');tri=src['xyz'];clr=src['rgb']
    a=load(out/'camera.json')['chosen']
    for name,b,e in [('scene',a['bearing'],a['elevation']),('overhead',0.,90.)]:
        view=look(tri,b,e,2000,1350,.035)
        rgb,z,idx=paint(tri,view,flat(tri,clr),ortho=True)
        writepic(out/(name+'.png'),rgb)
    log(root,'rendered',len(tri))
if __name__=='__main__':pretty_mesh(path_for(*sys.argv[1:]))
