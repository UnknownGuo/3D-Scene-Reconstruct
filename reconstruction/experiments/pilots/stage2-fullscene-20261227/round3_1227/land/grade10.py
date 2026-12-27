"""Separate geometry-only diagnostic. Replace free, small vertical rises with inward triangular slopes, no material changes."""
from core import *
import numpy as np,sys
from pathlib import Path
X=Path(__file__).resolve().parents[1];B=X.parent/'round2';sys.path.insert(0,str(B/'ground_d'));from geometry import topology

def normal(p):return np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
def run(s):
 d=X/'landexp'/sys.argv[1]/s;d.mkdir(parents=True,exist_ok=False);r=X/'motion'/s/'interp.npz';t=np.load(r);old=t['v'];g=np.load(Path('ground_d/out')/s/'Terrain.npz');base=g['v'].astype('f4');f=g['f'];wall=t['vertical'];fixed=t['fixed'];nv=len(old);ids=np.unique(f[wall]);xy,xyi=np.unique(base[ids,:2],axis=0,return_inverse=True);xyi=xyi.reshape(-1);bottom=np.full(len(xy),np.inf);top=-bottom.copy();np.minimum.at(bottom,xyi,old[ids,2]);np.maximum.at(top,xyi,old[ids,2]);h=top-bottom;free=(old[ids,2]==top[xyi])&(~fixed[ids])&(h[xyi]<.35)&(h[xyi]>.002)&(np.bincount(xyi)[xyi]==2);move=ids[free];span=h[xyi[free]];axis=normal(old[f[wall]].astype('f8'))[:,:2];direction=np.zeros((nv,2));
 for j in range(3):np.add.at(direction,f[wall,j],-axis/np.maximum(1.e-15,np.linalg.norm(axis,axis=1)[:,None]))
 direction=direction[move];direction/=np.maximum(1e-12,np.linalg.norm(direction,axis=1))[:,None];stage=old.copy();allow=np.maximum(0,.1849-np.linalg.norm((old[move,:2]-base[move,:2]).astype('f8'),axis=1));L=np.minimum(allow,np.maximum(.10,span*1.4));delta=np.c_[direction*L[:,None],-np.minimum(np.maximum(0,.0949+(old[move,2]-base[move,2])),span*.48)];scale=np.ones(nv);mask=np.zeros(nv,'?');mask[move]=True;face=np.any(mask[f],1);I=f[face];side=wall[face];
 def conflict(p,q):
  a=q-p;u=normal(p);w=normal(q);v=2*normal((p+q)*.5)-.5*(u+w);sign=np.stack([u,v,w],1);lift=np.einsum('fij,fkj->fik',sign,a).max((1,2));fold=(sign[:,:,2].min(1)<u[:,2]*.45);return (lift>1e-12)|fold|(np.sum(w*u,axis=1)<.05*np.sum(u*u,axis=1))
 for j in range(66):
  stage[move]=old[move].astype('f8')+scale[move,None]*delta;q=stage[I].astype('f8');bad=conflict(base[I].astype('f8'),q)|conflict(old[I].astype('f8'),q)
  if not bad.any():break
  who=np.unique(I[bad]);who=who[mask[who]];assert len(who);scale[who]*=.57 if j<8 else 0
 else:raise AssertionError('failed conservative taper')
 z=topology(stage,f);assert z['single_sheet']and not any(z[k]for k in ['degenerate_faces','self_intersections','nonmanifold_vertices']),z;changed=np.any(stage!=old,axis=1);selected=changed[f].any(1);assert not np.any(changed&fixed);assert not np.any(selected&(g['evidence']==0));np.savez_compressed(d/'surface.npz',v=stage,changed=selected);np.savez_compressed(d/'interp.npz',v=stage,vertical=wall,fixed=fixed);V=f[wall];before=normal(old[V].astype('f8'));after=normal(stage[V].astype('f8'));assert np.all(after[:,2]>=0)
 def stats(sel):
  flat=sel&(after[:,2]==0);ok=sel&~flat;steep=sel&(after[:,2]<np.linalg.norm(after,axis=1)*np.cos(np.radians(60)));return dict(n=int(sel.sum()),tapered=int(ok.sum()),vertical_before_m2=float(np.linalg.norm(before[sel],axis=1).sum()*.5),vertical_after_m2=float(np.linalg.norm(after[flat],axis=1).sum()*.5),over60_m2=float(np.linalg.norm(after[steep],axis=1).sum()*.5))
 whole=stats(np.ones(len(V),'?'));roi={}
 for rec in load(X/'private/robust9/registry.json'):
  if rec['site']==s:roi[rec['key']]=stats((np.max(abs(old[:,:2]-rec['xyz'][:2]),1)<=rec['width']*.5)[V].all(1))
 save(d/'metrics.json',dict(site=s,script=sha(__file__),source=sha(r),out=sha(d/'surface.npz'),topology=z,region='all D5 riser triangle vertices in the nominal XY square of the camera, not a visibility assertion',roi=roi,whole=whole,vertices=int(changed.sum()),faces=int(selected.sum()),iterations=j+1,limit_m=.35,slope_only=True));print(s,j+1,changed.sum(),whole,roi,flush=True)
for s in sys.argv[2:]:run(s)
