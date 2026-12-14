#!/usr/bin/env python3
"""Project M2 voted vehicle faces into train images and extract conservative crops (CPU only)."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
import cv2,open3d as o3d

def main(a):
 root=Path(a.root); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
 sys.path.insert(0,a.pipeline)
 import colmap_io,mesh_io
 rows=list(csv.DictReader(open(root/'input/L1_frames_aug.csv',newline='',encoding='utf-8-sig')))
 if any(r['split']=='test' for r in rows): raise ValueError('test frame in M2 frame table')
 frames={int(r['global_index']):r for r in rows if r['split']=='train' and r['region']=='A'}
 model=colmap_io.read_model(a.model)
 man=json.load(open(root/'input/L1_mesh_manifest.json'))['meshes']['A']
 mesh=mesh_io.load_mesh(man['path'],allow_degenerate=True); V,F=mesh['vertices'],mesh['faces']
 scene=o3d.t.geometry.RaycastingScene()
 tmesh=o3d.t.geometry.TriangleMesh(o3d.core.Tensor(V,dtype=o3d.core.Dtype.Float32),o3d.core.Tensor(F,dtype=o3d.core.Dtype.UInt32))
 scene.add_triangles(tmesh)
 instances=[]
 for p in sorted((root/'instances_aug/instances').glob('A_v*/stats.json')):
  st=json.load(open(p))
  if st.get('kind')!='vehicle' or st.get('status')!='accepted': continue
  fi=np.loadtxt(p.parent/'source_faces.csv',skiprows=1,dtype=int,ndmin=1)
  fi=fi[(fi>=0)&(fi<len(F))]
  if len(fi): instances.append((st,p.parent.name,fi))
 print(f'instances={len(instances)} train_frames={len(frames)} faces={len(F)}')
 # deterministic surface evidence: every face centroid and vertices (deduplicated).
 evid=[]
 for st,name,fi in instances:
  tri=V[F[fi]]
  pts=np.concatenate([tri.mean(axis=1)[:,None,:],tri],axis=1).reshape(-1,3)
  pts=np.unique(np.round(pts,5),axis=0)
  evid.append(pts)
 records=[]; per_instance={name:[] for _,name,_ in instances}
 for gi,row in sorted(frames.items()):
  image=model.by_name.get(row['filename'])
  if image is None: continue
  cam=model.camera_for_image(image); W,H=int(cam['width']),int(cam['height'])
  R,t,C=model.pose(image)
  origins=[]; dirs=[]; refs=[]
  proj={}
  for ii,((st,name,fi),pts) in enumerate(zip(instances,evid)):
   uv,z=colmap_io.project(model,image,pts)
   good=(z>0)&np.isfinite(uv).all(axis=1)&(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H)
   if good.sum()<2: continue
   ix=np.flatnonzero(good); q=pts[ix]
   dv=q-C; dist=np.linalg.norm(dv,axis=1); d=dv/np.maximum(dist[:,None],1e-9)
   origins.extend([C]*len(q)); dirs.extend(d); refs.extend([(ii,int(k),float(dd)) for k,dd in zip(ix,dist)])
   box=[float(uv[good,0].min()),float(uv[good,1].min()),float(uv[good,0].max()),float(uv[good,1].max())]
   proj[ii]=(box,good.sum(),len(pts))
  if not dirs: continue
  rays=np.column_stack([np.asarray(origins,np.float32),np.asarray(dirs,np.float32)])
  hits=scene.cast_rays(o3d.core.Tensor(rays,dtype=o3d.core.Dtype.Float32))['t_hit'].numpy()
  vis={ii:[0,0] for ii in proj}
  for (ii,k,dist),hit in zip(refs,hits):
   vis[ii][1]+=1
   if np.isfinite(hit) and hit >= dist-max(.18,.006*dist): vis[ii][0]+=1
  segp=root/'seg/A'/f"seg_{gi}.npz"; metap=root/'seg/A'/f"seg_{gi}.json"
  if not segp.is_file() or not metap.is_file(): continue
  meta=json.load(open(metap))
  with np.load(segp,allow_pickle=False) as z:
   labels=z['label_map']; conf=z['conf_map'].astype(np.float32); classes=[str(x) for x in z['classes'].tolist()]
  if 'vehicle' not in classes: continue
  vehicle=(labels==classes.index('vehicle')+1).astype(np.uint8)
  n,cc,stats,cents=cv2.connectedComponentsWithStats(vehicle,8)
  sx= W/labels.shape[1]; sy=H/labels.shape[0]
  comps=[]
  for ci in range(1,n):
   x,y,w,h,area=stats[ci]
   if area<35: continue
   comps.append((ci,[x*sx,y*sy,(x+w)*sx,(y+h)*sy],int(area)))
  dets=[]
  for bi,b in enumerate(meta.get('box_xyxy',[])):
   q=meta.get('mask_quality',[])
   if bi>=len(q) or q[bi].get('class')!='vehicle': continue
   # boxes are on model input grid; convert to original resolution.
   scale=W/float(meta['model_wh'][0])
   dets.append((bi,[float(x)*scale for x in b],q[bi]))
  for ii,(gb,nvis,ntot) in proj.items():
   vv,nn=vis[ii]; vr=vv/max(nn,1)
   if vr<a.min_visible: 
    records.append({'global_index':gi,'instance_id':instances[ii][1],'source_face_ids':';'.join(map(str,instances[ii][2])),'projected_bbox':'','visible_ratio':round(vr,4),'decision':'reject_occluded','reason':'raycast_visible_sample_ratio'}); continue
   gx1,gy1,gx2,gy2=gb
   gm=[gx1,gy1,gx2,gy2]; ga=max(0,gx2-gx1)*max(0,gy2-gy1)
   # Require an independent SAM vehicle box match as well as a class-mask component.
   sm=[]
   for dbi,db,quality in dets:
    ix1=max(gm[0],db[0]); iy1=max(gm[1],db[1]); ix2=min(gm[2],db[2]); iy2=min(gm[3],db[3])
    inter=max(0,ix2-ix1)*max(0,iy2-iy1)
    union=ga+max(0,db[2]-db[0])*max(0,db[3]-db[1])-inter
    siou=inter/max(1,union)
    if siou>=a.min_iou: sm.append((siou,dbi,db,quality))
   if not sm:
    records.append({'global_index':gi,'instance_id':instances[ii][1],'source_face_ids':';'.join(map(str,instances[ii][2])),'projected_bbox':json.dumps(gm),'visible_ratio':round(vr,4),'decision':'reject_no_sam_box','reason':'no_vehicle_sam_box_iou'}); continue
   sm.sort(reverse=True,key=lambda z:z[0]); sam=sm[0]
   if len(sm)>1 and sm[1][0]>=sam[0]*a.ambiguity_ratio:
    records.append({'global_index':gi,'instance_id':instances[ii][1],'source_face_ids':';'.join(map(str,instances[ii][2])),'projected_bbox':json.dumps(gm),'visible_ratio':round(vr,4),'sam_box_iou':round(float(sam[0]),4),'decision':'reject_ambiguous','reason':'multiple_sam_vehicle_boxes_match'}); continue
   match=[]
   for ci,cb,area in comps:
    x1=max(gm[0],cb[0]); y1=max(gm[1],cb[1]); x2=min(gm[2],cb[2]); y2=min(gm[3],cb[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    iou=inter/max(1,ga+(cb[2]-cb[0])*(cb[3]-cb[1])-inter)
    if iou>=a.min_iou: match.append((iou,ci,cb,area))
   if not match:
    records.append({'global_index':gi,'instance_id':instances[ii][1],'source_face_ids':';'.join(map(str,instances[ii][2])),'projected_bbox':json.dumps(gm),'visible_ratio':round(vr,4),'decision':'reject_no_mask_match','reason':'no_vehicle_component_bbox_iou'}); continue
   match.sort(reverse=True); best=match[0]
   # nearby second component overlapping projected bbox means ambiguous, refuse.
   if len(match)>1 and match[1][0]>=best[0]*a.ambiguity_ratio:
    records.append({'global_index':gi,'instance_id':instances[ii][1],'source_face_ids':';'.join(map(str,instances[ii][2])),'projected_bbox':json.dumps(gm),'visible_ratio':round(vr,4),'decision':'reject_ambiguous','reason':'multiple_vehicle_components_match'}); continue
   biou,ci,cb,area=best
   # require enough native pixel support after scaling and adequate mask confidence.
   scale_px=(area*sx*sy)
   if scale_px<a.min_area_px:
    records.append({'global_index':gi,'instance_id':instances[ii][1],'source_face_ids':';'.join(map(str,instances[ii][2])),'projected_bbox':json.dumps(gm),'visible_ratio':round(vr,4),'bbox_iou':round(float(biou),4),'sam_box_index':int(sam[1]),'sam_box_iou':round(float(sam[0]),4),'component_area_px':int(scale_px),'decision':'reject_small','reason':'mask_pixel_area_below_min'}); continue
   overlaps=[x for x in comps if x[0]!=ci and max(0,min(gm[2],x[1][2])-max(gm[0],x[1][0]))*max(0,min(gm[3],x[1][3])-max(gm[1],x[1][1]))>0]
   if overlaps:
    records.append({'global_index':gi,'instance_id':instances[ii][1],'source_face_ids':';'.join(map(str,instances[ii][2])),'projected_bbox':json.dumps(gm),'visible_ratio':round(vr,4),'bbox_iou':round(float(biou),4),'decision':'reject_overlap','reason':'neighbor_vehicle_mask_in_projected_bbox','overlap_components':len(overlaps)}); continue
   # Store aligned mask crop first; delay photo decoding until after per-instance ranking.
   x1=max(0,int(min(gm[0],cb[0])-a.margin)); y1=max(0,int(min(gm[1],cb[1])-a.margin)); x2=min(W,int(max(gm[2],cb[2])+a.margin)); y2=min(H,int(max(gm[3],cb[3])+a.margin))
   name=f"{instances[ii][1]}_gi{gi}"
   fullmask=Image.fromarray((cc==ci).astype(np.uint8)*255).resize((W,H),Image.Resampling.NEAREST)
   fullmask.crop((x1,y1,x2,y2)).save(out/f"{name}_mask.png")
   rec={'global_index':gi,'image_id':int(row['image_id']),'filename':row['relative_path'],'split':'train','instance_id':instances[ii][1],'instance_numeric_id':int(instances[ii][0]['instance_id']),
    'source_face_ids':';'.join(map(str,instances[ii][2])),'source_face_count':len(instances[ii][2]),'projected_bbox':json.dumps(gm),'component_bbox':json.dumps(cb),
    'visible_ratio':round(vr,4),'bbox_iou':round(float(biou),4),'sam_box_index':int(sam[1]),'sam_box_iou':round(float(sam[0]),4),'component_area_px':int(scale_px),'mask_confidence_mean':round(float(conf[cc==ci].mean()),4),
    'occlusion_overlap_components':len(overlaps),'crop_xyxy_source':[x1,y1,x2,y2],'crop_wh':[x2-x1,y2-y1],'rgba_file':name+'.png','mask_file':name+'_mask.png','decision':'accept','reason':'visible_mask_bbox_match'}
   records.append(rec); per_instance[instances[ii][1]].append(rec)
 # keep only top K accepted frames per instance, ordered by visibility, IoU, mask pixels.
 accepted=set()
 for name,rs in per_instance.items():
  rs.sort(key=lambda r:(r['visible_ratio'],r['bbox_iou'],r['component_area_px']),reverse=True)
  for r in rs[:a.views_per_instance]: accepted.add((name,r['global_index']))
 for r in records:
  if r.get('decision')=='accept' and (r['instance_id'],r['global_index']) not in accepted:
   r['decision']='reject_view_cap'; r['reason']='lower_ranked_than_per_instance_view_cap'
   (out/r['rgba_file']).unlink(missing_ok=True); (out/r['mask_file']).unlink(missing_ok=True)
 # Decode each selected source frame once, then emit aligned RGBA crops.
 by_frame={}
 for r in records:
  if r.get('decision')=='accept': by_frame.setdefault(r['global_index'],[]).append(r)
 for gi, selected in by_frame.items():
  row=frames[gi]; source=Path(a.photo_root)/row['relative_path']
  with Image.open(source) as im: photo=im.convert('RGB')
  for r in selected:
   x1,y1,x2,y2=map(int,r['crop_xyxy_source'])
   if photo.size[0] != int(model.camera_for_image(model.by_name[row['filename']])['width']):
    raise ValueError('source image width mismatches COLMAP camera')
   crop=photo.crop((x1,y1,x2,y2)).convert('RGBA')
   alpha=Image.open(out/r['mask_file']).convert('L')
   if alpha.size != crop.size: raise ValueError('aligned mask/crop shape mismatch')
   crop.putalpha(alpha); crop.save(out/r['rgba_file'])
   gray=crop.convert('L'); gray.save(out/r['rgba_file'].replace('.png','_gray.png'))
   r['gray_file']=r['rgba_file'].replace('.png','_gray.png')
 fields=sorted(set().union(*(r.keys() for r in records))) if records else []
 with open(out/'view_quality.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(records)
 with open(out/'instance_contact.csv','w',newline='') as f:
  w=csv.writer(f); w.writerow(['instance_id','numeric_id','source_face_ids','area_m2','centroid_x','centroid_y','centroid_z','accepted_views','gi_list'])
  for st,name,fi in instances:
   ok=[r for r in records if r.get('instance_id')==name and r.get('decision')=='accept']
   w.writerow([name,st['instance_id'],';'.join(map(str,fi)),st.get('area_m2'),st.get('centroid_x'),st.get('centroid_y'),st.get('centroid_z'),len(ok),';'.join(str(r['global_index']) for r in ok)])
 counts={}
 for r in records: counts[r['decision']]=counts.get(r['decision'],0)+1
 (out/'summary.json').write_text(json.dumps({'schema':'m4.vehicle.views.v1','frames_train':len(frames),'instances':len(instances),'decisions':counts,'crop_count':sum(r.get('decision')=='accept' for r in records),'mask_count':sum(r.get('decision')=='accept' for r in records),'grayscale_count':sum(r.get('decision')=='accept' for r in records),'gpu_used':False},indent=2)+'\n')
 print(json.dumps({'instances':len(instances),'train_frames':len(frames),'records':len(records),'decisions':counts,'crops':len(list(out.glob('*.png')))},indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--root',default='/home/guo/data2/colmap_dense/m2')
 p.add_argument('--model',default='/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1/outA_prior/0')
 p.add_argument('--pipeline',default='/home/guo/data2/worktrees/3D-Scene-Construct_m1/pipeline')
 p.add_argument('--photo-root',default='/home/guo/data3/dji_data/溧水/倾斜摄影/小区')
 p.add_argument('--out',default='/home/guo/data2/colmap_dense/m4_20261215/vehicle')
 p.add_argument('--min-visible',type=float,default=.45); p.add_argument('--min-iou',type=float,default=.10)
 p.add_argument('--ambiguity-ratio',type=float,default=.85); p.add_argument('--min-area-px',type=float,default=350)
 p.add_argument('--views-per-instance',type=int,default=4); p.add_argument('--margin',type=int,default=20)
 main(p.parse_args())
