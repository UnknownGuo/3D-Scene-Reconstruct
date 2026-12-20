from common import *
import sqlite3,shutil
def allowed(s,names,expected,purpose):
 check(purpose in ('model','transfer','preflight'),'sealed evaluation queue')
 m=model(s);check(list(names) and len(names)==len(set(names)) and all(n in m for n in names),'unfrozen or non-modeling')
 if purpose=='model':check(set(names)==set(m),'partial pool')
 check(all(expected[n]==m[n]['sha256'] for n in names),'digest list')
 return paths(s,names)
def verify_db(path,names):
 with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
  check(db.execute('pragma integrity_check').fetchone()==('ok',),'db corrupt')
  got=set(q[0] for q in db.execute('select i.name from images i join keypoints k using(image_id) join descriptors d using(image_id) where k.rows=d.rows and k.rows>0'))
  check(set(names)==got and db.execute('select count(*) from images').fetchone()[0]==len(got),'incomplete features')
  pairs=db.execute('select count(*) from matches').fetchone()[0]
  check(pairs==len(got)*(len(got)-1)//2 and db.execute('select count(*) from two_view_geometries where rows>0').fetchone()[0]>0,'incomplete matching')
def stage(s,w,imgs,rec):
 q=w/'stage';(q/'images').mkdir(parents=True)
 mapping={}
 for i,im in enumerate(sorted(rec.images.values(),key=lambda im:im.name)):
  n=f'f{i:04}.JPG';mapping[n]=im.name
 m=model(s);files=allowed(s,list(mapping.values()),{k:v['sha256'] for k,v in m.items()},'transfer')
 for n,p in zip(mapping,files):
  check(m[mapping[n]]['sha256']==sha(p),'staging source');shutil.copyfile(p,q/'images'/n)
 (q/'sparse').mkdir()
 import pycolmap as pc
 r=pc.Reconstruction(rec)
 inv={v:k for k,v in mapping.items()}
 for im in r.images.values():im.name=inv[im.name]
 r.write_text(str(q/'sparse'));save(q/'name_map.json',mapping)
def sparse(s,w,md):
 import pycolmap as pc
 from geometry import align,errors
 t=time.time();data=allowed(s,list(md),md,'model')
 imgs=w/'input';imgs.mkdir()
 for n,p in zip(md,data):
  check(sha(p)==md[n],'input digest');(imgs/n).symlink_to(p)
 db=w/'db.db';opt=pc.FeatureExtractionOptions(num_threads=6,max_image_size=1600);opt.sift.max_num_features=3200
 pc.extract_features(db,imgs,camera_mode=pc.CameraMode.SINGLE,extraction_options=opt,device=pc.Device.cpu)
 pc.match_exhaustive(db,matching_options=pc.FeatureMatchingOptions(num_threads=8),device=pc.Device.cpu)
 verify_db(db,md)
 inc=pc.IncrementalPipelineOptions();inc.num_threads=6;inc.random_seed=73
 maps=pc.incremental_mapping(db,imgs,w/'sparse',options=inc);check(len(maps)>0,'mapper')
 best=max(maps.values(),key=lambda m:m.num_reg_images());ims=sorted(best.images.values(),key=lambda im:im.name)
 names=[i.name for i in ims];m=model(s);check(len(ims)>6,'sparse')
 A=np.array([i.cam_from_world().inverse().translation for i in ims]);B=np.array([[m[n][k] for k in ('x','y','rel_alt')] for n in names],float)
 check(np.isfinite(B).all(),'missing altitudes');fit=np.arange(len(A))%4!=0
 sc,R,t0=align(A[fit],B[fit]);best.transform(pc.Sim3d(sc,pc.Rotation3d(R),t0));C=np.array([i.cam_from_world().inverse().translation for i in ims])
 check(np.max(abs(C-(sc*A@R.T+t0)))<1e-6,'metric frame')
 stage(s,w,imgs,best)
 save(w/'metrics.json',dict(n=len(names),missing=sorted(set(md)-set(names)),reproj=best.compute_mean_reprojection_error(),held=np.array(names)[~fit],XYZ=errors((C-B)[~fit]),R=R,t=t0,scale=sc,time_s=time.time()-t))
 shutil.rmtree(imgs)
