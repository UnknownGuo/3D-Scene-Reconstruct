"""Development cameras only. Independent flatness review plus conservative water-surface colour evidence. No RGB->species claims."""
import sys, json, os, math
from pathlib import Path
import numpy as np, shapely as shp, cv2
from scipy import ndimage as nd
from core import P, sha, sites, load, req, save
from observations import geometry,depth
from crop_roofs import ModelingImages
from PIL import Image
cv2.setNumThreads(1)

def screen(site, out):
 out.mkdir(parents=True, exist_ok=False)
 sm=P/'revision2/terrain/sample'/(site+'.npz'); d=np.load(sm); step=float(d['step']); origin=d['bounds'][:2]
 wet=d['m']==list(d['materials']).index('water'); corners=d['corners']; h=corners.mean(-1); n=int(wet.sum())
 prior=load(P/'revision2/terrain/qa'/(site+'.json'))
 filled=[]
 for c in prior.get('components',[]):
  if c.get('keep',True):continue
  ij=tuple(np.array(c['cells']).T); z=corners[ij]; err=float(np.max(abs(z-c['wl'])))
  filled.append({**c,'water_verified':bool(wet[ij].all() and err<.001),'dz_after_m':err})
 # Detect islands strictly enclosed by a single 8-connected water body. No morphology before inventory.
 holes=nd.binary_fill_holes(wet,structure=np.ones((3,3),bool)) & ~wet
 comp,K=nd.label(holes,np.ones((3,3)));islands=[]
 for i,sl in enumerate(nd.find_objects(comp),1):
  mask=comp==i; adj=nd.binary_dilation(mask)&wet; levels=h[adj]; elev=h[mask]; loc=np.argwhere(mask)[elev.argmax()]
  islands.append(dict(id=i,cell=loc.tolist(),cells=len(elev),max_dz_m=float(elev.max()-np.median(levels)),water_range_m=float(np.ptp(levels)),min_support_code=int(d['e'][mask].min())))
 result=dict(site=site,sample_sha=sha(sm),water_cells=n,rescanned_previous=filled,confirmed_false_pillars_remaining=sum(not x['water_verified'] for x in filled),islands=islands,
  high_islands_pending=sum(x['max_dz_m']>2 for x in islands),patches=[],unscreened_interior_cells=int(np.sum(wet & ~np.isfinite(corners).all(2))),
  scope='locked water footprint; view support screened separately; spectral classes inferred and do not set water elevation')
 if n==0:
  save(out/'audit.json',result);return
 result['water_nonflat_cells']=int((np.ptp(corners[wet],axis=1)>.001).sum())
 rc=np.argwhere(wet); xy=origin+(rc[:,::-1]+.5)*step; xyz=np.c_[xy,h[wet]]; cams=geometry(site); images=ModelingImages()
 # Select cameras independently per tile. Distinct physical perspectives only, no data-dependent holdout selection.
 from collections import defaultdict
 jobs=defaultdict(list); tiles=(rc//28); keys=np.unique(tiles,axis=0)
 C=np.array([c['C'] for c in cams]); R=np.array([c['R'] for c in cams]); K=np.array([c['K'] for c in cams]); HS=np.array([c['shape'][::-1] for c in cams]);
 for key in keys:
  idx=np.where((tiles==key).all(1))[0]; ctr=xyz[idx].mean(0); delta=C-ctr; dist=np.linalg.norm(delta,axis=1); unit=delta/dist[:,None]; ray=np.einsum('nij,nj->ni',R,-delta); pix=np.einsum('nij,nj->ni',K,ray);uv=pix[:,:2]/np.maximum(ray[:,2:],1e-4)
  ids=np.flatnonzero((ray[:,2]>2)&(unit[:,2]>.58)&(uv>32).all(1)&(uv<HS-32).all(1));weights=unit[:,2]**2*K[:,0,0]/dist; chose=[]
  for ix in ids[np.argsort(-weights[ids],kind='stable')]:
   if any(np.dot(unit[ix],unit[j])>math.cos(math.radians(10)) for j in chose):continue
   chose.append(ix);jobs[int(ix)].append(idx)
   if len(chose)==6:break
 rgb=np.zeros((n,6,3),np.uint8); tex=np.zeros((n,6),np.float32); ids=np.full((n,6),-1,np.int32); cnt=np.zeros(n,np.int16); frame={};agree=np.zeros(n,np.int16);occ=np.zeros(n,np.int16)
 for ix in sorted(jobs):
  c=cams[ix];idx=np.concatenate(jobs[ix]);x=(xyz[idx]-C[ix])@R[ix].T;uv=x@K[ix].T;uv=uv[:,:2]/np.maximum(uv[:,2:],1e-6); uv=np.rint(uv).astype(int);inside=(x[:,2]>0)&(uv>=6).all(1)&(uv<HS[ix]-6).all(1);u,v=uv[inside].T; idx=idx[inside];z=x[inside,2];zref=depth(c)[v,u]
  clear=(zref<=0)|(np.abs(zref-z)<.65);occ[idx]+=(zref>0)&(zref<z-.65);agree[idx]+=(zref>0)&clear;idx=idx[clear];u=u[clear];v=v[clear]
  if not len(idx):continue
  path,im,checksum=images.get(c);frame[ix]=dict(name=c['name'],sha256=checksum,role=c['role'],sequence=ix,depth_sha256=c['sha256'])
  lum=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f4');sd=np.sqrt(np.maximum(cv2.blur(lum**2,(9,9))-cv2.blur(lum,(9,9))**2,0));color=cv2.blur(im,(5,5)); k=cnt[idx];rgb[idx,k]=color[v,u];tex[idx,k]=sd[v,u];ids[idx,k]=ix;cnt[idx]+=1
 result.update(frames=len(frame),cells_three_views=int((cnt>=3).sum()),cells_depth_corroborated=int((agree>=2).sum()),depth_occlusion_events=int(occ.sum()))
 good=ids>=0;r,g,b=np.moveaxis(rgb.astype(float),-1,0);chroma=2*g-r-b
 # Tier 1: high-excess green + nonuniform texture relative to surrounding open water. Tier 2: ochre shoal candidate, no height change.
 inner=nd.distance_transform_edt(wet)[wet]>2.5
 bg=good & inner[:,None];green_floor=max(26.,float(np.median(chroma[bg]))+15.) if bg.any() else 26.
 algae=(g-r>8)&(g-b>9)&(chroma>green_floor)&(tex>4.5)&(g>52)&good
 sand=(r>b+23)&(r>g+5)&(g>b+7)&(tex>3)&(r>90)&good
 result['green_threshold']=green_floor
 result['spectral_candidates']={}
 for kind,hits in [('floating_vegetation',algae),('shoal',sand)]:
  mask=np.zeros(wet.shape,bool);mask[wet]=inner&(hits.sum(1)>=3)&(hits.sum(1)>=.66*cnt)&(occ<2)
  result['spectral_candidates'][kind]=int(mask.sum()); labels,num=nd.label(mask)
  for ix in np.where(np.bincount(labels.ravel())[1:]>=8)[0]+1:
   pcs=np.where(labels[wet]==ix)[0];elev=xyz[pcs,2]
   if np.ptp(elev)>.001:continue
   qxy=xy[pcs];half=step/2; poly=shp.coverage_union_all(shp.box(*(np.c_[qxy-half,qxy+half].T))).simplify(.21,preserve_topology=True)
   shape=poly.buffer(-.16,quad_segs=3).buffer(.14,quad_segs=3).simplify(.045,preserve_topology=True)
   if shape.is_empty or not shape.is_valid:continue
   tri=shp.constrained_delaunay_triangles(shape);q=shp.get_coordinates(tri).reshape(-1,4,2)[:,:3];v,f=np.unique(q.reshape(-1,2),return_inverse=True,axis=0);f=f.reshape(-1,3)
   t=v[f];neg=(t[:,1,0]-t[:,0,0])*(t[:,2,1]-t[:,0,1])<(t[:,2,0]-t[:,0,0])*(t[:,1,1]-t[:,0,1]);f[neg]=f[neg,::-1]
   tag='AQ_%04d'%len(result['patches']);np.savez(out/(tag+'.npz'),v=np.c_[v,np.full(len(v),elev.mean()+.003)],f=f.astype('i4'))
   votes=np.bincount(ids[pcs][hits[pcs]],minlength=len(cams));order=np.argsort(-votes,kind='stable'); frames=[dict(frame[int(j)],votes=int(votes[j])) for j in order if votes[j]>0]
   result['patches'].append(dict(id=tag,kind=kind,mesh=tag+'.npz',inferred=True,material='grass' if kind=='floating_vegetation' else 'soil_wet',rt_omit=True,area_m2=shape.area,water_z=float(elev.mean()),xy=qxy.mean(0).tolist(),views_min=int(hits[pcs].sum(1).min()),frames=frames,evidence='multiview chromatic texture on flat water; not species, substrate or bathymetry; missing stereo allowed and reported',depth_two=int((agree[pcs]>=2).sum()),cells=len(pcs)))
 np.savez_compressed(out/'votes.npz',rgb=rgb,tex=tex,ids=ids,rc=rc,depth_ok=agree,occluded=occ)
 save(out/'frames.json',frame); save(out/'audit.json',result);print(site,n,len(frame),result['spectral_candidates'],len(result['patches']),result['high_islands_pending'],flush=True)
if __name__=='__main__':
 for site in sys.argv[2:] or sites:screen(site,Path(sys.argv[1])/site)
