"""Private, modeling-only, rectify the original directly at crop resolution; verify against locked MVS image."""
import sys,cv2,math,pycolmap as pc,json,hashlib
from pathlib import Path
from core import *
from observations import geometry,depth
from crop_roofs import ModelingImages
from PIL import Image
from functools import lru_cache
cv2.setNumThreads(1)
@lru_cache(1)
def bundle(s):
 cams=geometry(s);q=PIPE/'runs'/s/'t05_r1';public=PIPE/'outdoor/jobs'/s/'first';src=None;frames=None;expected={};mapping={}
 if sites[s]['adapter']=='area_model':
  cfg,frames=a_frames();frames={Path(t['file']).name:t for t in frames.values()};req(len(frames)==len(cams),'ambiguous flight');src=Path(cfg['photos']).expanduser();M=None
 elif q.is_dir():
  path=q/'stage' if (q/'stage').is_dir()else q; M=pc.Reconstruction(path/'sparse_metric_txt');src=path/'images';expected={row['sha256']:row['rel_path'] for row in load(q.parent/'freeze/freeze_v1.json')['photos']if row['group']=='modeling'}
 else:
  info=load(public/'source.json');M=pc.Reconstruction(public/'metric');src=Path(info['root']);mapping={t['name']:t for t in info['files'] if t['role']=='model'}
 return cams,src,M,frames,expected,mapping

def sensor(site,cam):
 cams,src,M,frames,expected,mapping=bundle(site);name=cam['name'];req(cam['role']=='modeling' and Path(name).name==name,'not eligible');delta=None
 if M is None:
  z=frames[name];file=src/z['file'];require_name=z['file'];rc=np.array(z['K']);f0=rc[0,0];D=np.array(z['D']);size=[z['w'],z['h']];delta=float(np.max(abs(np.array(z['R'])-cam['R'])));req(delta<.0001,'camera rotation drift')
  def project(x,y):
   r=x*x+y*y;d=1+D[0]*r+D[1]*r*r+D[4]*r*r*r
   return rc[0,0]*(x*d+2*D[2]*x*y+D[3]*(r+2*x*x))+rc[0,2],rc[1,1]*(y*d+2*D[3]*x*y+D[2]*(r+2*y*y))+rc[1,2]
 else:
  im=M.find_image_with_name(name);c=im.camera;size=[c.width,c.height];delta=float(np.linalg.norm(im.projection_center()-location(site)-cam['C']));req(delta<.001 and np.max(abs(im.cam_from_world().rotation.matrix()-cam['R']))<1.e-6,'raw camera drift');req(c.model_name=='SIMPLE_RADIAL',c.model_name);f0,cx,cy,k=c.params
  file=src/mapping[name]['rel_path']if mapping else src/name;require_name=mapping[name]['rel_path'] if mapping else None
  def project(x,y):
   radial=f0*(1+k*(x*x+y*y));return x*radial+cx,y*radial+cy
 h=sha(file)
 if mapping:req(mapping[name]['sha256']==h,'source changed')
 elif expected:req(h in expected,'raw not modeling');require_name=expected[h]
 img=cv2.imread(str(file),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION);req(list(img.shape[1::-1])==size,'incorrect source resolution')
 return img,project,h,require_name,float(f0),delta

def views(site,t):
 if t.get('full_axis'):
  c=next((i,z)for i,z in enumerate(bundle(site)[0])if z['name']==t['full_axis']);i,cam=c;x=cam['R']@(np.asarray(t['xyz'])-cam['C']);p=cam['K']@x;u,v=np.rint(p[:2]/p[2]).astype(int);z=depth(cam)[v-3:v+4,u-3:u+4];valid=z[np.isfinite(z)&(z>0)];delta=float(np.median(valid)-x[2]) if len(valid)>4 else None;return 0.,i,[100,80,1280,800],delta,('no_depth' if delta is None else 'depth_consistent'if abs(delta)<.9 else 'foreground'if delta<0 else 'behind')
 cams=bundle(site)[0];C=np.asarray([c['C']for c in cams]);R=np.asarray([c['R']for c in cams]);K=np.asarray([c['K']for c in cams]);sz=np.array([c['shape'][::-1]for c in cams]);p=np.array(t['xyz']);r=C-p;distance=np.linalg.norm(r,axis=1);u=r/distance[:,None];x=np.einsum('ijk,ik->ij',R,-r);uv=np.einsum('ijk,ik->ij',K,x)[:,:2]/x[:,2:];w=np.round(t['width']*K[:,0,0]/x[:,2]).clip(64,4000);h=np.round(w*.625);xy=np.rint(uv-np.stack([w,h],1)*.5);inframe=(xy>=2).all(1)&((xy+np.stack([w,h],1))<=sz-2).all(1)&(x[:,2]>3)&(u[:,2]>.18)
 a=float(t.get('elevation',.72));score=(w**.45)*np.exp(-5*(a-u[:,2])**2)*np.maximum(.45,1-.95*np.linalg.norm(uv/sz-.5,axis=1))
 if 'normal' in t:
  dot=u@np.array(t['normal']);score*=np.maximum(0,dot);inframe&=dot>.15
 if 'direction' in t:score*=np.exp(u@np.array(t['direction']))
 if t.get('support'):
  ok=np.array([z['name'] in t['support']for z in cams]);score*=np.where(ok,100.,1.)
 ix=np.where(inframe)[0];req(len(ix)>0,('no camera with full crop',t['key']));order=ix[np.argsort(-score[ix],kind='stable')];results=[]
 for i in order[:14]:
  z=depth(cams[i]);a0,b0=np.rint(uv[i]).astype(int);zroi=z[b0-3:b0+4,a0-3:a0+4];good=zroi[np.isfinite(zroi)&(zroi>0)];diff=float(np.median(good)-x[i,2]) if len(good)>4 else None
  state='no_depth' if diff is None else 'depth_consistent' if abs(diff)<t.get('tol',.9)else 'foreground' if diff<0 else 'behind';metric=score[i]*{'depth_consistent':1.,'no_depth':.65,'behind':.44,'foreground':.08}[state];results.append((metric,int(i),xy[i].astype(int).tolist()+[int(w[i]),int(h[i])],diff,state))
 return max(results)

def register(site,t,out,images):
 k=t['key'];_,i,box,dz,state=views(site,t);cam=bundle(site)[0][i];path,rgb,checksum=images.get(cam);raw,project,hs,label,f0,delta=sensor(site,cam);K=cam['K'];x0,y0,w,h=box;W=1280;H=800;yy,xx=np.indices((H,W),dtype='f4');x=(x0+(xx+.5)*w/W-K[0,2])/K[0,0];y=(y0+(yy+.5)*h/H-K[1,2])/K[1,1];rx,ry=project(x,y);req(rx.min()>=.5 and ry.min()>=.5 and rx.max()<raw.shape[1]-.5 and ry.max()<raw.shape[0]-.5,'sensor border');im=cv2.remap(raw,(rx-.5).astype('f4'),(ry-.5).astype('f4'),cv2.INTER_LANCZOS4)
 small=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA);ref=rgb[y0:y0+h,x0:x0+w,::-1];A,B=(cv2.GaussianBlur(cv2.cvtColor(j,cv2.COLOR_BGR2GRAY),(5,5),1).ravel() for j in [small,ref]);ncc=float(np.corrcoef(A,B)[0,1]);target=out/'photo'/(k+'.png');req(cv2.imwrite(str(target),im),'save image')
 adj=np.array([[W/w,0,-x0*W/w],[0,H/h,-y0*H/h],[0,0,1.]])@K;pose=dict(C=cam['C'].tolist(),R=cam['R'].tolist(),K=adj.tolist(),size=[W,H]);ph=hashlib.sha256(json.dumps(pose,sort_keys=True).encode()).hexdigest()
 item=dict(t,**pose,site=site,role=cam['role'],sensor=label,raw_sha256=hs,raw_width=raw.shape[1],photo_sha=sha(target),photo_ncc=ncc,source_shape=list(rgb.shape[:2]),depth_status=state,delta_z=dz,frame_name=cam['name'],frame_idx=i,mvs_sha=checksum,source_delta=delta,roi=box,pose_hash=ph,native_width=round(w*f0/K[0,0]))
 print(site,k,i,state,dz,round(ncc,4),item['native_width'],flush=True);return item

def config():
 items=[{k:t[k]for k in ['key','site','width','elevation','xyz']} for t in load('private/fixed/registry.json')];
 for key,s,ix,w in [('atrium','industrial',0,23),('balcony','b_block',2,11),('gallery','b_block',8,16),('window','a_full',2,13),('wall','village_farm',1,9)]:
  ob=load(Path('arch/out')/s/'render_views.json')[ix];items.append(dict(key=key,site=s,xyz=ob['centre_m'],width=w,elevation=.56 if key!='atrium'else .9,support=[a['camera']for a in ob['views']],feature=ob['id']))
 for key,s,t,w in [('lamp','industrial','FX00001',12),('pole','village_farm','FX00003',17),('bench','plymouth','FX00002',5.8),('fence','reservoir','FX00001',12),('bench2','plymouth','FX00005',6.5),('barrier','industrial','FX00004',6),('mast','a_full','FX00013',15)]:
  p=Path('seat_v2')/s;x=next(z for z in load(p/'patch.json')['extras'] if z['id']==t);v=np.load(p/x['mesh'])['v'];items.append(dict(key=key,site=s,xyz=((v.max(0)+v.min(0))*.5).tolist(),width=w,elevation=.5,support=x['cameras'],feature=t,tol=1.25))
 s='industrial';p=Path('axis/out')/s
 for key,t,w in [('duct','AX0001',43),('joint','AX0002',15),('short','AX0004',22)]:
  v=np.load(p/(t+'.npz'))['v'];mid=(v.max(0)+v.min(0))*.5;vi=load(p/(t+'_views.json'));items.append(dict(key=key,site=s,xyz=mid.tolist(),width=w,elevation=.75,support=[a['camera']for a in vi],feature=t))
 next(t for t in items if t['key']=='duct')['full_axis']='F000212.JPG'
 p=load('water/out/reservoir/audit.json')['patches'][1];items.append(dict(key='shoal',site='reservoir',xyz=p['xy']+[p['water_z']],width=15.,elevation=.8,support=[a['name']for a in p['frames']],feature=p['id']))
 return items
if __name__=='__main__':
 out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False);(out/'photo').mkdir();images=ModelingImages();rows=[];requested=config();save(out/'requests.json',requested)
 for t in sorted(requested,key=lambda t:t['site']):
  req(t['site'] in sites and t['key'] not in [r['key']for r in rows],'registry collision');row=register(t['site'],t,out,images);row['support_frame']=row['frame_name']in t['support'] if 'support'in t else None;rows.append(row);save(out/'partial.json',rows)
 save(out/'registry.json',rows)
