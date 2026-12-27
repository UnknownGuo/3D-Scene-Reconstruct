"""Recheck every actual bench seat/foot and frozen rejects on the D5 support surface."""
import json,sys,numpy as np
from pathlib import Path
G=Path(__file__).resolve().parent;R=G.parents[1]/'round2';F=R/'fixtures'
sys.path[:0]=[str(F),str(R/'src'),str(R.parent/'assets')]
from core import load,sha,save
from contact import Terrain
from reconstruct import Scene
from mount import model,rotate,assemble
from deliver_fx import safety,contact_depth,geometry
site='plymouth';rt=R/'assembled_d5'/site/'rt';m=load(rt/'manifest.json');ground=Terrain(rt,m['terrain']);prior=Scene(site);rows=load(F/'out'/site/'fallback.json');d={'site':site,'terrain':m['terrain']['xyz_sha256'],'accepted':[],'deferred':[]}
for o in load(R/'seat_v5'/site/'patch.json')['extras']:
 if o['kind']!='bench':continue
 p=R/'seat_v5'/site/o['mesh'];assert sha(p)==o['evidence']['mesh_sha'];v=np.load(p)['v'];gaps=[]
 for foot in o['feet_xyz']:
  near=v[np.linalg.norm(v[:,:2]-foot[:2],axis=1)<.089];toe=near[near[:,2]<near[:,2].min()+.025];gaps.append(float(np.min(toe[:,2]-ground.points(toe[:,:2]))))
 d['accepted'].append(dict(id=o['id'],toe_gap_m=gaps,views=len(set(o['cameras'])),template=o['evidence']['fit']['source']))
cams=geometry(site)
def d5ground(x):
 a=np.asarray(x);z=ground.points(a.reshape(-1,2));assert np.isfinite(z).all()
 return z if a.ndim>1 else float(z[0])
for q in rows['failed_fits']:
 c=q['candidate']
 if c['kind']!='bench':continue
 template='low_bench' if c['height']<.65 else 'bench';v,_,info=model(template);l,w,h=info['dimensions'];scale=float(np.clip(((c['length']/l)**2*(c['height']/h))**(1/3),.77,1.25));bottom=v[v[:,2]<.025];points=[]
 for sx in [-1.,1.]:
  for sy in [-1.,1.]:
   a=bottom[(sx*bottom[:,0]>0)&(sy*bottom[:,1]>0)]
   if len(a):points.append([*a[:,:2].mean(0),0.])
 xy=rotate(np.array(points)*scale,c['axis'],np.r_[c['xy'],0.])[:,:2];h0=prior.ground(xy);z=ground.points(xy)
 record=dict(reason=q['reason'],views=len(c['supports']),prior_max_deviation_m=float(abs(h0-np.median(h0)).max()),d5_max_deviation_m=float(abs(z-np.median(z)).max()),invalid_original_feet=sum(not prior.valid(a) for a in xy),max_height_change_m=float(abs(z-h0).max()),template=template,length_error_fraction=abs(l*scale/c['length']-1),height_error_fraction=abs(h*scale/c['height']-1))
 c['axis']=np.array(c['axis']);c['xy']=np.array(c['xy'])
 try:
  vv,_,_,_,feet,_=assemble(c,d5ground);contact=contact_depth(cams,c,feet);record['d5_contact_views']=[len(x) for x in contact];safety(prior,c,feet,vv,[],contact);record['d5_original_safety']='candidate_only_no_overlap_review'
 except ValueError as exc:record['d5_original_safety']=str(exc)
 d['deferred'].append(record)
save(G/'seats.json',d)
