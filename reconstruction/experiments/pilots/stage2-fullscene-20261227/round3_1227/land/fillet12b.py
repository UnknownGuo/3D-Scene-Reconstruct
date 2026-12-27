"""One-way cliff fairing trial (no remesh): same XY & indexed triangles.
A supported straight break is never automatically classified as a soil transition.
"""
from core import *
import numpy as np,sys
from pathlib import Path
X=Path(__file__).resolve().parents[1];B=X.parent/'round2';sys.path.insert(0,str(B/'ground_d'));from geometry import topology
from scipy.spatial import cKDTree
def normal(p):return np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
def run(s):
 d=X/'landexp'/sys.argv[1]/s;d.mkdir(parents=True,exist_ok=False);src=X/'motion'/s/'interp.npz';a=np.load(src);g=np.load(Path('ground_d/out')/s/'Terrain.npz');base=g['v'].astype('f4');old=a['v'];wall=a['vertical'];fixed=a['fixed'].copy();f=g['f'];T=f[wall];nv=len(old);ids=np.unique(T);zz,ix=np.unique(base[ids,:2],axis=0,return_inverse=True);ix=ix.ravel();idx=np.full(nv,-1,int);idx[ids]=ix;I=idx[T];N=len(zz);low=np.full(N,np.inf);high=-low.copy();np.minimum.at(low,ix,old[ids,2]);np.maximum.at(high,ix,old[ids,2]);rise=high-low;count=np.bincount(ix);info=np.zeros(N,bool);info[ix[fixed[ids]]]=True
 # Tangent persistence: suppress straight walls that have >=3m of bilateral aligned support.
 xy=old[T,:2].mean(1);axis=normal(old[T].astype('f8'))[:,:2];axis=axis/np.maximum(np.linalg.norm(axis,axis=1)[:,None],1.e-10);tan=axis[:,::-1]*[1,-1];P=cKDTree(xy);keep=np.zeros(len(T),bool)
 for i,nb in enumerate(P.query_ball_point(xy,r=2.25)):
  u=np.array(nb);v=xy[u]-xy[i];pr=v@tan[i];take=(np.abs(v@axis[i])<.14)&((axis[u]@axis[i])>.94);sel=pr[take];keep[i]=len(sel)>2 and np.ptp(sel)>=3
 # Isolated weak vertical joins only; no changes to observed, water, high or reserved faces.
 local_rise=np.ptp(old[T,2],1);hard=(keep|(local_rise>.64)|info[I].any(1)|(g['evidence'][wall]==0));rigid=np.zeros(len(f),bool);rigid[wall]=hard;fixed[T[hard]]=True
 stationary=np.zeros(N,bool);stationary[ix[fixed[ids]]]=True;allowed=(~stationary)&(count==2)&(rise>.006)&(rise<=.64);upper=ids[allowed[ix]&(old[ids,2]==high[ix])];pair=idx[upper];move=np.zeros(nv);limit=np.maximum(0.,old[:,2].astype('f8')-base[:,2]+.09485);move[upper]=np.minimum(limit[upper],rise[pair]-.0045)
 # Monotone 1-ring extension only onto unlocked non-wall triangles. Take lower envelopes, not a mean over the high and low vertices of a cliff.
 G=np.unique(np.vstack([f[:,[i,j]] for i,j in ((0,1),(1,2),(2,0))]),axis=0);i,j=np.vstack([G,G[:,::-1]]).T;ok=(idx[i]<0)&~fixed[i];i,j=i[ok],j[ok];weight=np.exp(-np.sum((old[i,:2]-old[j,:2])**2,1)/.62);den=np.bincount(i,weight,minlength=nv)
 for _ in range(3):
  smooth=np.bincount(i,weight*move[j],minlength=nv)/np.maximum(den,1.e-6);move=np.maximum(move,np.minimum(.75*smooth,limit))
 move[move<.0005]=0;V=old.copy();V[:,2]-=move.astype('f4')
 # Lowering per vertex is monotone in the R3 frame but may conflict with the original XY sweep. Revert the full affected fan; no change to the acceptance tolerance.
 u=f[np.any(np.any(old[:,:2]!=base[:,:2],1)[f],1)];start=base[u].astype('f8');roll=[]
 for _ in range(64):
  dlt=V[u].astype('f8')-start
  def moment(t):return (normal(start+t*dlt)[:,None]*dlt).sum(2)
  m0=moment(0);m1=moment(1);mb=2*moment(.5)-.5*(m0+m1);bad=np.maximum.reduce([m0,mb,m1]).max(1)>1e-12
  if not bad.any():break
  rollback=np.unique(u[bad]);rollback=rollback[V[rollback,2]!=old[rollback,2]];assert len(rollback);V[rollback]=old[rollback];roll.append((int(bad.sum()),int(len(rollback))))
 else:raise AssertionError('sweep conflict')
 changed=V[:,2]!=old[:,2];selected=np.any(changed[f],1);assert not np.any(changed&fixed);assert not np.any(selected&((g['evidence']==0)|rigid));assert np.all(V[:,2]<=old[:,2]);assert np.all(base[:,2]-V[:,2]<.0951);before=normal(old[T].astype('f8'));after=normal(V[T].astype('f8'));assert np.all((after*before).sum(1)>0)
 top=topology(V,f);assert top['single_sheet']and not any(top[k]for k in ['degenerate_faces','self_intersections','nonmanifold_vertices']),top
 # Side faces with a dry, unreliable classification can inherit the XY cover field. No override of the physical face labels.
 blend=np.zeros(len(f),bool);blend[wall]=(~hard)&(local_rise<=.64)&(~stationary[I].any(1))&(count[I]<=2).all(1);assert not np.any(blend&rigid)
 def stats(z):
  return dict(n=int(z.sum()),area_before=float(np.linalg.norm(before[z],axis=1).sum()*.5),area_after=float(np.linalg.norm(after[z],axis=1).sum()*.5),retained=int(hard[z].sum()),reduced=int(selected[wall][z].sum()),cover=int(blend[wall][z].sum()))
 roi={}
 for rec in load(X/'private/robust9/registry.json'):
  if rec['site']==s:roi[rec['key']]=stats((np.max(abs(old[:,:2]-rec['xyz'][:2]),1)<=rec['width']*.5)[T].all(1))
 np.savez_compressed(d/'surface.npz',v=V,changed=selected,blend=blend,rigid=rigid);np.savez_compressed(d/'interp.npz',v=V,vertical=wall,fixed=fixed);whole=stats(np.ones(len(T),'?'));save(d/'metrics.json',dict(site=s,source=sha(src),script=sha(__file__),out=sha(d/'surface.npz'),topology=top,roi=roi,whole=whole,upper=int(len(upper)),vertices=int(changed.sum()),locked=int(fixed.sum()),revert=roll,maximum=float((base[:,2]-V[:,2]).max()),scope='Separate terrain trial from R3 at same XY; does not change standing RT packages. Identical mask for unchanged geometry color control.'));print(s,whole,roi,flush=True)
for s in sys.argv[2:]:run(s)
