"""Whole-face veto supersedes a vertex-only positive. Legacy anomalies are not silently changed."""
from pathlib import Path
import sys,json,numpy as np
G=Path(__file__).resolve().parent;R=G.parents[1]/'round2';sys.path.insert(0,str(R/'src'))
from contact import Terrain,gap
from core import load,save,sha
rt=R/'assembled_d5/plymouth/rt';T=Terrain(rt,load(rt/'manifest.json')['terrain']);result={'site':'plymouth','legacy':{},'retry':{},'real_additions':[]}
def evaluate(file):
 with np.load(file) as a:v=a['v'];f=a['f']
 lo=v.min(0);hi=v.max(0);ground=T.tri[((T.tri.max(1)[:,:2]>=lo[:2])&(T.tri.min(1)[:,:2]<=hi[:2])).all(1)]
 d=gap(v[f],ground,True);g,x,y,z,face=d[np.argmin(d[:,0])];assert abs(T.local(v[f])-g)<1e-7
 return dict(sha=sha(file),min_gap_m=float(g),xy_m=[x,y],face=int(face),face_z_m=z,terrain_z_m=T.points(np.array([[x,y]]))[0],top_z_m=hi[2],min_vertex_gap_m=np.min(v[:,2]-T.points(v[:,:2])))
for x in load(R/'seat_v5/plymouth/patch.json')['extras']:
 if x['kind']!='bench':continue
 result['legacy'][x['id']]={key:evaluate(R/'seat_v5/plymouth'/x[k]) for key,k in [('display','mesh'),('rt','rt_mesh')]}
for k in ['display','rt']:result['retry'][k]=evaluate(G/('monotone_candidate_'+k+'.npz'))
result['retry']['status']='reject_full_footprint' if min(result['retry'][k]['min_gap_m'] for k in ['display','rt'])<0 else 'needs_review'
save(G/'release.json',result);print(result)
