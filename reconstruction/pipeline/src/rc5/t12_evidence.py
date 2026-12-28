from geometry import *
from plyfile import PlyData
from PIL import Image
import ctypes as ct
lib=ct.CDLL(str(P/'releases/rc5-dev/raster.so'))
lib.raster.argtypes=[ct.c_int]*3+[ct.c_void_p]*4;lib.raster.restype=None
lib.raster_camera.argtypes = lib.raster.argtypes
lib.raster_camera.restype = None


def render(tri, colors, f):
    R, t, _, K, w, h = f
    tri = np.asarray(tri, dtype=float)
    clr = np.ascontiguousarray(colors, np.uint8)
    if (tri.ndim != 3 or tri.shape[1:] != (3, 3) or clr.shape != (len(tri), 3)
            or not (0 < w < 2**31 and 0 < h < 2**31 and len(tri) < 2**31)):
        raise ValueError("invalid evidence array")
    camera = tri.reshape(-1, 3) @ R.T + t
    geo = np.ascontiguousarray(camera @ K.T, np.float64)
    if not np.isfinite(geo).all():
        raise ValueError("nonfinite projection")
    dep = np.full((h, w), 1e8, "f")
    buf = np.full((h, w, 3), [27, 36, 46], "u1")
    lib.raster_camera(len(tri), w, h, geo.ctypes.data, clr.ctypes.data, dep.ctypes.data, buf.ctypes.data)
    return buf, dep


def create(s,mode):
 root=work(s);out=root/mode;d,mp,c,_=dense(s,root);m=load(out/'mesh.json')
 mesh=np.load(out/'triangles.npz');x,X,y,Y=rect(s)
 tri=mesh['xyz']+np.array([x,y,0]);keys,ix=np.unique(mesh['name'],return_inverse=True)
 palette=dict(terrain=[177,157,122],vegetation=[174,185,94],water=[40,156,220],building=[234,139,72],vehicle=[241,67,56],tree=[42,150,85],trunk=[108,70,38])
 C=np.array([palette[m[k]['cls']] for k in keys],float)[ix]
 ph=np.array([m[k]['source']=='placeholder' for k in keys])[ix];C[ph]=[207,80,141]
 normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-10)
 C*=.64+.36*abs(normals@np.array([.5,.4,.76]))[:,None]
 a=PlyData.read(c)['vertex'];p=cloud_xyz(c);col=np.stack([a[k] for k in ('red','green','blue')],1)
 sel=roi(p,rect(s));p=p[sel];col=col[sel];rec=pc.Reconstruction(str(d/'sparse'));ims={i.name:i for i in rec.images.values()}
 sp=load(root/'split.json');ns=sp['dev']+sp['extra']
 ids={'reservoir':[1,7,15,23,24,17,3],'village_farm':[3,5,8,12,15,18,21,25],'b_block':[0,3,7,11,14,18,22,24]}[s]
 info=[]
 for j in ids:
  n=ns[j];f=frame(ims[n]);w,h=f[-2:]
  xyz,z,ok=project(p,f)
  order=np.flatnonzero(ok);order=order[np.argsort(-z[ok])]
  uv=xyz[order].astype(int);pc0=np.full((h,w,3),[27,36,46],'u1')
  pc0[uv[:,1],uv[:,0]]=col[order]
  pic=np.asarray(Image.open(d/'images'/n).convert('RGB'));pred,dep=render(tri,C,f);clean,dc=render(tri[~ph],C[~ph],f)
  file=f'view-{j:02}.jpg'
  sheet=Image.fromarray(np.concatenate([pic,pc0,pred,clean],1));sheet.resize((4*700,round(h*700/w)),Image.Resampling.LANCZOS).save(out/file,quality=93)
  info.append(dict(id=j,view=n,file=file,points=len(order),occupied=int((dep<1e7).sum()),without=int((dc<1e7).sum()),size=[h,w],K=f[3],R=f[0],t=f[1],C=f[2],blend=load(out/'reopen.json')['sha']))
 save(out/'views.json',info);print(s,mode,len(info))
if __name__=='__main__':
 for s in sys.argv[2:] or SITES:create(s,sys.argv[1])
