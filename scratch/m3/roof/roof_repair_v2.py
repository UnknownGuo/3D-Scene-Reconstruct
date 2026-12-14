#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/guo/data2/colmap_dense/m3_20261215/src/pipeline');import mesh_io
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--attrs',required=True);p.add_argument('--region',required=True);p.add_argument('--out',required=True);p.add_argument('--min-area',type=float,default=25);p.add_argument('--min-share',type=float,default=.25);a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True);entry=json.load(open(a.manifest))['meshes']['A'];reg=json.load(open(a.region));m=mesh_io.load_mesh(entry['path']);V=np.asarray(m['vertices'],float);F=np.asarray(m['faces'],int);M=np.asarray(entry['transform']['matrix']);V=V@M[:3,:3].T+M[:3,3];tri=V[F];fc=tri.mean(1);cr=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);ar=np.linalg.norm(cr,axis=1)/2;nz=np.abs(cr[:,2]/np.maximum(np.linalg.norm(cr,axis=1),1e-12));z=np.load(a.attrs);lab=z['label_id'];ev=z['evidence_type'];cw=z['class_weight'];vw=z['all_class_view_count'];N=len(F)
e=F[:,[0,1,1,2,2,0]].reshape(-1,2);e.sort(1);o=np.lexsort((e[:,1],e[:,0]));same=np.all(e[o[1:]]==e[o[:-1]],axis=1);pa=np.stack([o[:-1][same]//3,o[1:][same]//3],1);pa=pa[pa[:,0]!=pa[:,1]]
centers=[]
for b in reg['L1']['buildings']:
 q=M@np.array([b['cx'],b['cy'],reg['ground']+b['h'],1]);centers.append(q[:3])
prop=np.zeros(N,bool);patches=[]
for bi,(x,y,h) in enumerate(centers,1):
 roi=np.hypot(fc[:,0]-x,fc[:,1]-y)<22;idx=np.flatnonzero(roi&(nz>.5)&(fc[:,2]>reg['ground']+8));mask=np.zeros(N,bool);mask[idx]=1;pp=pa[mask[pa[:,0]]&mask[pa[:,1]]]; parent={int(i):int(i) for i in idx}
 def find(v):
  while parent[v]!=v: parent[v]=parent[parent[v]];v=parent[v]
  return v
 for u,v in pp:
  ru,rv=find(int(u)),find(int(v))
  if ru!=rv: parent[max(ru,rv)]=min(ru,rv)
 roots=np.array([find(int(i)) for i in idx]); unique=np.unique(roots)
 wall=roi&(nz<.5)&(lab==1)&(ev==1);wallv=int(vw[wall,1].max()) if wall.any() else 0
 for root in unique:
  f=idx[roots==root];area=float(ar[f].sum())
  if area<a.min_area:continue
  votes=(cw[f]*ar[f,None]).sum(0);share=float(votes[1]/max(votes.sum(),1e-9));views=int(vw[f,1].max());ok=share>=a.min_share and views>=3 and wallv>=2
  patches.append(dict(building=bi,faces=len(f),area_m2=area,building_vote_share=share,building_views=views,observed_facade_views=wallv,accepted=bool(ok),labels=np.bincount(lab[f],minlength=8).tolist()))
  if ok:prop[f[(lab[f]!=1)&(ev[f]!=1)]]=1
new=lab.copy();ne=ev.copy();new[prop]=1;ne[prop]=2;payload={k:z[k] for k in z.files};payload.update(label_id=new,evidence_type=ne,source_label_id=lab,source_evidence_type=ev,roof_inferred_candidate=prop.astype(np.uint8));np.savez_compressed(out/'A_04_mesh_attributes_audited.npz',**payload)
r={'parameters':{'min_patch_area_m2':a.min_area,'min_building_vote_share':a.min_share,'min_class_views':3,'min_observed_facade_views':2,'height_above_ground_m':8,'abs_nz':.5},'patches':patches,'new_inferred_faces':int(prop.sum()),'labels_before':np.bincount(lab,minlength=8).tolist(),'labels_after':np.bincount(new,minlength=8).tolist(),'evidence_before':np.bincount(ev,minlength=3).tolist(),'evidence_after':np.bincount(ne,minlength=3).tolist(),'mesh_digest':entry['digest'],'note':'original direct vote attrs retained; observed frozen; only inferred/unknown roof candidates relabeled'};(out/'roof_audit_v2.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
