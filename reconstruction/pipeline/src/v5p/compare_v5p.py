"""Matched registered cameras and fixed planimetric masks; private modeling images only."""
from core import *
from t12_evidence import render
import shutil
dest=P/'releases/v5-01p/reader/media';dest.mkdir(exist_ok=True,parents=True)
PAL=np.array([[0,0,0]]+[c['rgb'] for c in load(P/'configs/scene_vocab_macro7.json')['classes']])
def shade(t,c):
 n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.maximum(1e-9,np.linalg.norm(n,axis=1,keepdims=True))
 return clip8(c*(.61+.39*np.abs(n@np.array([.32,.40,.86]))[:,None]))
def write(path,x,width=920):
 im=Image.fromarray(x)
 if im.width>width:im=im.resize((width,round(width*im.height/im.width)),Image.Resampling.LANCZOS)
 im.save(path,quality=91,method=4)
def ortho(t,c,N,size,eye,offset=0):
 # Matching orthographic raster for the presentation and geometry controls.
 import ctypes as ct
 from t12_evidence import lib
 w,h=size;zaxis=np.asarray(eye,float);zaxis/=np.linalg.norm(zaxis);right=np.cross([0,0,1.],zaxis);right/=np.linalg.norm(right);up=np.cross(zaxis,right)
 B=np.column_stack([right,-up,-zaxis]);xyz=t.reshape(-1,3)@B;bounds=N@B;sc=.91*min(np.array(size)/np.maximum(.001,np.ptp(bounds,axis=0)[:2]))
 xyz[:,:2]=(xyz[:,:2]-(bounds.min(0)+bounds.max(0))[:2]/2)*sc+np.array([w,h])/2
 xyz[:,2]+=1500
 geo=np.ascontiguousarray(xyz,np.float64);col=np.ascontiguousarray(c,np.uint8);dep=np.full((h,w),1e8,'f');buf=np.full((h,w,3),[235,240,242],'u1')
 lib.raster(len(t),w,h,geo.ctypes.data,col.ctypes.data,dep.ctypes.data,buf.ctypes.data)
 return buf
def run(s):
 out=base(s)/"v5-01p";q=load(out/'qa.json');assert q['sha']==sha(out/'V5.blend')
 d,mp,_,dp,fs=geo(s);o,shape=properties(rect(s));root=work(s)/'legacy_masks';v=load(root/'views.json')
 p=np.load(out/'plane.npz');e=p['e'];a=np.load(out/'land.npz')
 assert hashlib.sha256(e.tobytes()).hexdigest()==load(out/'domain.json')['e_sha']
 m=np.load(out/'render.npz');tri=m['xyz'];layer=m['layer'];col=shade(tri,m['rgb']);show=~np.isin(layer,[7,8])
 old=np.load(root/'triangles.npz');t0=old['xyz'];meta=load(root/'mesh.json');keys,idx=np.unique(old['name'],return_inverse=True)
 cmap=dict(terrain=[177,157,122],vegetation=[174,185,94],water=[40,156,220],building=[234,139,72],vehicle=[241,67,56],tree=[42,150,85],trunk=[108,70,38])
 colors=np.array([cmap[meta[k]['cls']] for k in keys]);colors[[meta[k]['source']=='placeholder' for k in keys]]=[207,80,141]
 c0=shade(t0,colors[idx]);pal={'vehicle':7,'tree':3,'trunk':3,'terrain':2,'water':6,'vegetation':4,'building':1};c1=shade(t0,PAL[[pal[meta[k]['cls']] for k in keys]][idx])
 # Identical camera and framing for pre/post; box is fixed to original XY and measured height interval.
 N=np.array([[x,y,z] for x in [0,shape[1]*.5] for y in [0,shape[0]*.5] for z in [float(tri[:,:,2].min()),float(tri[:,:,2].max())]])
 eye=[.48,-.85,1.09]
 for typ,t,c in [('original',t0,c0),('paint',t0,c1),('model',tri,col),('clear',tri[show],col[show])]:
  write(dest/(s+'-'+typ+'.webp'),ortho(t,c,N,(1300,1000),eye),1300)
 write(dest/(s+'-top.webp'),ortho(tri,col,N,(1400,1050),[0,-.0001,1]),1400)
 # Reference area is a vertical projection of a fixed XY footprint to an identical plane in each camera.
 xy=cellxy(e,o);flat=float(np.median(p['grade'][e]));pts=np.column_stack([xy,np.full(len(xy),flat)])
 rel=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])*.25
 footprint=(pts[:,None]+rel)[...,[[0,1,2],[0,2,3]],:].reshape(-1,3,3)
 fc=np.zeros((len(footprint),3),'u1');tri=tri+np.r_[o,0];t0=t0+np.r_[o,0]
 res=[]
 for row in v:
  n=row['view'];f=fs[n];assert n in mp and np.allclose(f[0],row['R']) and np.allclose(f[1],row['t'])
  k=str(row['id']);prefix=s+'-'+k+'-'
  sheet=Image.open(root/row['file']);w,h=sheet.size;w=w//4
  for i,tag in enumerate(['photo','cloud']):sheet.crop((i*w,0,(i+1)*w,h)).save(dest/(prefix+tag+'.webp'),quality=92)
  mask=render(footprint,fc,f)[1]<1e7
  result=dict(view=row['id'],pixels=int(mask.sum()))
  for tag,t,c in [('old',t0,c0),('paint',t0,c1),('v5',tri,col),('off',tri[show],col[show])]:
   img0,b=render(t,c,f);result[tag]=int(((b>=1e7)&mask).sum())
   write(dest/(prefix+tag+'.webp'),img0,900)
  assert result['old']==result['paint']
  res.append(result)
 area=a['src']>0;wet=a['w']>0;ph=(a['src']==4)|(a['w']==4);all0=area|wet
 summary=dict(n=e.size,area=area.sum(),water=wet.sum(),e=e.sum(),all=all0.sum(),all_e=(all0&e).sum(),close=(all0&~ph).sum(),close_e=(e&all0&~ph).sum(),ph=ph.sum(),land_ph=(a['src']==4).sum(),water_ph=(a['w']==4).sum(),visible_veg=(a['src']==3).sum(),terrain_observed=(a['src']==1).sum(),inferred=(a['src']==2).sum(),reference_z=flat)
 for tag in ['old','paint','v5','off']:summary[tag]=sum(r[tag] for r in res)/max(1,sum(r['pixels'] for r in res))
 summary['regressed']=[q['view'] for q in res if q['v5']>q['old']]
 print(s,summary,flush=True);save(out/'compare.json',dict(summary=summary,frames=res))
if __name__=='__main__':
 for s in sys.argv[1:] or sites:run(s)
