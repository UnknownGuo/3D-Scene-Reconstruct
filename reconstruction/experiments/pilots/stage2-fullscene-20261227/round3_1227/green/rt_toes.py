"""Read-only D5 RT inputs. Write optional independently fitted proxy meshes, no RT mutation."""
import numpy as np,sys,json
from pathlib import Path
G=Path(__file__).resolve().parent;R=G.parents[1]/'round2';sys.path[:0]=[str(R/'src'),str(R.parent/'assets')]
from contact import Terrain,readmesh
from curate import cgal
from core import save,sha,load
p=R/'assembled_d5/plymouth/rt';m=load(p/'manifest.json');H=Terrain(p,m['terrain']);q=G/'rt_candidates';q.mkdir(exist_ok=True);out={}
for x in m['objects']:
 if x['kind']!='bench':continue
 v,f=readmesh(p/x['mesh']);old=np.load(R/'seat_v5/plymouth'/(x['id']+'_rt.npz'));assert np.array_equal(old['v'],v) and np.array_equal(old['f'],f) and len(f)==36 and len(v)==24
 u=v.copy();before=[];after=[]
 for i in [1,2]:
  part=f[12*i:12*i+12];ids=np.unique(part);assert np.array_equal(ids,np.arange(8*i,8*i+8));low=ids[::2];assert u[low,2].max()<u[ids[1::2],2].min()
  before.append(H.local(v[part]));u[low,2]=H.points(u[low,:2]);u[low,2]+=.0001-H.local(u[part]);after.append(H.local(u[part]));assert 0<=after[-1]<.005
 assert max(abs(u[:,2]-v[:,2]))<.095 and cgal(u,f)==dict(valid=True,closed=True,intersect=False)
 dest=q/(x['id']+'.npz');np.savez_compressed(dest,v=u,f=f);out[x['id']]=dict(input_sha=sha(p/x['mesh']),terrain=m['terrain']['xyz_sha256'],candidate_sha=sha(dest),prior_signed_gap_m=before,candidate_signed_gap_m=after,topology=cgal(u,f),max_change_m=float(max(abs(u[:,2]-v[:,2]))),status='candidate only; not deployed')
save(q/'audit.json',out);print(out)
