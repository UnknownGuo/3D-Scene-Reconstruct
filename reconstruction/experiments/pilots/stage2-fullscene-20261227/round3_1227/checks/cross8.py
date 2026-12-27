from core import *
from pathlib import Path
import numpy as np,ctypes,sys
from collections import Counter
from functools import lru_cache
from rtmodel import readmesh
from curate import cgal
from scipy.spatial import cKDTree
X=Path(__file__).resolve().parents[1];A=X/'assess8'/sys.argv[1];H=X/'checks/intersect8.so';lib=ctypes.CDLL(str(H));lib.clash.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_int];lib.clash.restype=ctypes.c_int;rows={}
def collide(a,b,segment=False):
 a=np.ascontiguousarray(a,'d');b=np.ascontiguousarray(b,'d');assert (a.shape==(2,3) if segment else a.shape[1:]==(3,3))and b.shape[1:]==(3,3);i=lib.clash(a.ctypes.data,0 if segment else len(a),b.ctypes.data,len(b));assert i in (0,1),i;return bool(i)
tri=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]]);seg=np.array([[.25,.25,1.],[.25,.25,-1.]])
assert collide(tri,tri)and not collide(tri+1,tri)and collide(seg,tri,True)and not collide(seg+5,tri,True)
def main(s):
 d=X/'joined8'/s;rt=d/'rt';past=Path('assembled_d5',s,'rt');plan=load(d/'delta.json');stamp=load(A/(s+'.json'));m=load(rt/'manifest.json');prev=load(past/'manifest.json');display=sha(d/'model.blend');assert stamp['model']==display==m['bundle']['display'] and stamp['code']==sha(X/'checks/meshcheck8.py') and stamp['test']==sha('checks/cgal');acted={z['id']:z for z in plan['lamp']['records'] if z['changed']};assert set(acted)==set(stamp['rows']);out={};rows[s]=dict(display=display,rt=sha(rt/'manifest.json'),code=sha(__file__),predicates=sha(H),rows=out,prior=sha(past/'manifest.json'))
 if not acted:return
 now={z['id']:z for z in m['objects'] if z['kind']!='terrain'};old={z['id']:z for z in prev['objects']if z['kind']!='terrain'}
 def broad(dic):
  tags=list(dic);b=np.asarray([dic[k]['bbox_m']for k in tags]);assert b.shape==(len(tags),2,3);return tags,b
 tags,b=broad(now);otags,ob=broad(old)
 @lru_cache(maxsize=100)
 def mesh(k,prior=False):
  dic=old if prior else now;v,f=readmesh((past if prior else rt)/dic[k]['mesh']);q=np.asarray(dic[k]['bbox_m']);assert np.all(v.min(0)>=q[0]-1.e-4)and np.all(v.max(0)<=q[1]+1.e-4);return v,f
 def test(k,pts,prior=False,beam=False):
  p=pts.reshape(-1,3);lo=p.min(0)-1.e-4;hi=p.max(0)+1.e-4;keys,B=(otags,ob)if prior else (tags,b);ids=np.flatnonzero(np.all((B[:,0]<=hi)&(B[:,1]>=lo),axis=1));bad=[]
  for j in ids:
   who=keys[j]
   if k==who and not beam:continue
   v,f=mesh(who,prior);t=v[f];z=t[((t.min(1)<=hi)&(t.max(1)>=lo)).all(1)]
   if len(z)and collide(pts,z,beam):bad.append(who)
  return bad
 V,F=readmesh(rt/m['terrain']['file']);tri=V[F];lo,hi=tri.min(1),tri.max(1);mid=(lo+hi)*.5;radius=np.abs(hi-lo).max(1)*.5;large=np.flatnonzero(radius>3.);tree=cKDTree(mid);print('RT GEO',s,len(tags),len(tri),flush=True)
 for k,z in acted.items():
  v,f=mesh(k);u,g=mesh(k,True);stat=cgal(v,f);q=v[f];cross=test(k,q);base=test(k,u[g],True);bads=[];success=[];source=np.asarray(z['test_origin']);
  for j,t in enumerate(z['rays']):
   end=np.array(t['xyz'])+[0,0,.07];segment=np.array([source,end]);blocked=test(k,segment,False,True);lower=segment.min(0)-.0001;upper=segment.max(0)+.0001;data=tree.query_ball_point((lower+upper)/2,3.001+(upper-lower).max()/2,p=np.inf);ix=np.unique(np.concatenate([np.asarray(data,dtype=int),large]));ix=ix[((lo[ix]<=upper)&(hi[ix]>=lower)).all(1)];
   if len(ix)and collide(segment,tri[ix],True):blocked.append('Terrain')
   eligible=t['asphalt'] and t['ground_source'] in ('observed','inferred') and t['nz']>.90 and source[2]>end[2]+1.;success.append(bool(eligible and not blocked));bads.append(blocked if eligible else ['unqualified_ground'])
  out[k]=dict(cgal_display=stamp['rows'][k]['valid'],cgal_rt=stat==dict(valid=True,closed=True,intersect=False),overlap=cross,prior=base,clear=success,blocked=bads,display_clear=[t['clear']for t in z['rays']]);
 print('RESULT',s,len(out),sum(bool(x['overlap'])for x in out.values()),sum(not x['clear'][0]or sum(x['clear'])<4 for x in out.values()),flush=True)
for s in sites:main(s)
save(A/'dual.json',rows)
