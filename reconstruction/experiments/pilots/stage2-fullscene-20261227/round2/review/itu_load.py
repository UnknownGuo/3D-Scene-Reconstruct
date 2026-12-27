"""Optional Sionna RT 2.2.0, single-host, 3.5GHz, LLVM monochrome polarized loader. Do not share with concurrent solves."""
from core import *
from perface import continuous, scenario
from rtmodel import readmesh,digest
import importlib.metadata

def open_joined(d):
 d=Path(d).resolve();p=d/'eaves/plan.json';m=load(p);bind={}
 for ver,token in [('','radio'),('welded','welded')]:
  rt=d/ver/'rt';m0=load(rt/'manifest.json');ck=load(rt.parent/'rt_check.json');req(m[token]==sha(rt/'manifest.json')==ck['file_sha256']['manifest.json'],'manifest');req(ck['status']=='pass'and ck['all_positions_bitwise'] and ck['all_indices_bitwise']and not ck['merge_shapes'],'rt cold');files={k:sha(rt/k) for k in ck['file_sha256']};req(files==ck['file_sha256'],'library mismatch');files['faces.bin']=sha(rt/'faces.bin');req(files['faces.bin']==m0['face_hash'],'faces');req(sha(rt/'topology/surface.npz')==m0['terrain_index_sha256'],'triangle source');files['surface']=m0['terrain_index_sha256'];
  for x in m0['objects']:
   v,f=readmesh(rt/x['mesh']);req(x['xyz_sha256']==digest(v) and x['tri_sha256']==digest(f),'mesh drift '+x['id'])
  bind[token]=files
 a=scenario(d/'welded/rt');req(abs(float(a[0].frequency[0])-3.5e9)<256,'frequency');b=continuous(a[0],d);req(set(b)==set(m['ids']),'wrong assignment');return a,b,bind
