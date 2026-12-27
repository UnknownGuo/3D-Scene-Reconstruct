from core import *
from collections import defaultdict
import cv2,numpy as np,sys,hashlib
from pathlib import Path
X=Path(__file__).resolve().parents[1];mode=sys.argv[1];path=X/'private'/('wall12_'+mode);primary=X/'private/wall12_original';root=path/'line';stamp=lambda x:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def walls(H,m,F,rgb):
 # Visibility pairs: require two faces sharing an edge. Water and objects separately budgeted.
 points=[];valid=H>=0;data={};mask=np.zeros(H.shape,bool);contrast=np.zeros(H.shape,'f4');cover=np.zeros(H.shape,'?')
 for ax in (0,1):
  a,b=[np.take(H,j,axis=ax)for j in [np.arange(H.shape[ax]-1),np.arange(1,H.shape[ax])]];y,x=np.nonzero((a>=0)&(b>=0)&(a!=b));i,j=a[y,x],b[y,x];k=(m[i]!=m[j])&(m[i]!=water_id)&(m[j]!=water_id);adj=(F[i,:,None]==F[j,None,:]).any(2).sum(1)==2;ok=adj&k;y,x=y[ok],x[ok];ii=np.abs(np.diff(rgb.astype('i2'),axis=ax)).max(2);sel=(slice(None,-1),slice(None)) if ax==0 else (slice(None),slice(None,-1));contrast[sel]=np.maximum(contrast[sel],ii);mask[y,x]=True;points.extend(ii[y,x].tolist());data[str(ax)]=dict(visible=len(i),nonwet_change=int(k.sum()),adj=int(ok.sum()),disjoint=int((~adj&k).sum()))
 return np.array(points),mask,contrast,valid&(m[H]!=water_id),data
q90=lambda v:float(np.percentile(v,90))if len(v)else None
for t in load(path/'registry.json'):
 key=t['key'];site=t['site'];D=Path('private/clean5') if (Path('private/clean5/after')/(key+'.png')).is_file() else Path('private/clean_attach5');water_id=load(Path('assembled_d5',site,'rt/manifest.json'))['material_names'].index('water');p=primary/'model'/(key+'.png');q=path/'model'/p.name;a,b=[load(x.with_suffix('.json'))for x in (p,q)];T=np.load(Path('ground_d/out',site,'Terrain.npz'));F=T['f'];mat=T['mat'];S=np.load(X/'landexp/fillet12b'/site/'surface.npz');V=[np.load(X/'motion'/site/'interp.npz')['v'],S['v'] if mode!='coat' else np.load(X/'motion'/site/'interp.npz')['v']];hits=[];files=[];layers=[];names=load(Path('assembled_d5',site,'rt/manifest.json'))['material_names'];R={};m=mat;assert a['model_sha']==sha(X/'native11'/site/'model.blend') and b['model_sha']==sha(X/'landexp/fillet12b'/site/mode/'model.blend')
 for j,(which,im,ev)in enumerate(zip(['before','after'],[p,q],[a,b])):
  fn=[primary,path][j]/'line'/(key+'_after.npz');raw=np.load(fn);h=raw['hit'];assert str(raw['pose'])==ev['pose_hash']==t['pose_hash'] and str(raw['model'])==ev['model_sha'] and ev['sha256']==sha(im);assert str(raw['faces'])==stamp(F.astype('i4')) and str(raw['material'])==stamp(mat.astype('i4')) and str(raw['xyz'])==stamp(V[j]);hits.append(h);files.append(sha(fn));layers.append(walls(h,mat,F,cv2.imread(str(im))))
  o=h;rgb=cv2.imread(str(im)).astype('i2');vals=defaultdict(list);when=which
  for axis in (0,1):
   l,r=[np.take(o,j,axis=axis)for j in [np.arange(o.shape[axis]-1),np.arange(1,o.shape[axis])]];y,x=np.nonzero((l>=0)&(r>=0)&(m[l]!=m[r])&(m[l]!=water_id)&(m[r]!=water_id));i,j=l[y,x],r[y,x];ok=(F[i,:,None]==F[j,None,:]).any(2).sum(1)==2;cr=np.abs(np.diff(rgb,axis=axis)).max(2)[y,x]
   for u0,v0,w0 in zip(m[i[ok]],m[j[ok]],cr[ok]):vals['/'.join(sorted([names[u0],names[v0]]))].append(w0)
  for k,v in vals.items():R.setdefault(k,{})[when]=dict(n=len(v),p90=float(np.percentile(v,90)),median=float(np.median(v)),max=int(max(v)))
 (po,mo,go,vo,do),(pn,mn,gn,vn,dn)=layers;mask=vo&vn;common=mo&mask;rad=np.ones((3,3),'u1');qa,qb=[q90(cv2.dilate(k,rad)[common])for k in (go,gn)];assert a['pose_hash']==b['pose_hash']
 out=dict(key=key,old=a['model_sha'],new=b['model_sha'],pose=t['pose_hash'],seams_old=len(po),seams_after=len(pn),old_map=files[0],new_map=files[1],pairs=R,calc=sha(__file__),common_dry=int(mask.sum()),old_seam_common=int(common.sum()),old_directions=do,new_directions=dn,q90_peak_before=qa,q90_peak_after=qb,self_q90_before=q90(po),self_q90_after=q90(pn),scope='Rendered RGB max-channel absolute difference. Shared-edge change of dry physical labels. Self: at each model seam; peak: 3x3 at old seam, both visible dry terrain. First geometric triangle, not opacity. Not an edge location metric.')
 save(root/(key+'_direct.json'),out);print(key,len(po),len(pn),int(common.sum()),(qa,qb),(q90(po),q90(pn)),flush=True)