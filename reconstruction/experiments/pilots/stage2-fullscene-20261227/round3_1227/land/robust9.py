from pathlib import Path
from core import *
import numpy as np,sys
import scipy.sparse as sp
X=Path(__file__).resolve().parents[1];B=X.parent/'round2';sys.path.insert(0,str(B/'ground_d'));from geometry import topology
from rtmodel import readmesh
D=X/'landexp'/sys.argv[1];R=load(X/'private/joint_view/registry.json')
def apply(s):
 src=X/'motion'/s;d=D/s;d.mkdir(parents=True,exist_ok=False);p=src/'Terrain.npz';t=np.load(p);I=np.load(src/'interp.npz');m=load(X/'joined8'/s/'rt/manifest.json');v=I['v'];f=t['f'];wet=t['mat']==m['material_names'].index('water');side=I['vertical'];fixed=I['fixed'].copy();fixed[f[side|wet]]=True;assert np.all(v==t['v']);rt=B/'assembled_d5'/s/'rt';base,tri=readmesh(rt/m['terrain']['file']);assert np.array_equal(f,tri);a=f[~(wet|side)];Z=v[:,2].astype(float);b0=base[:,2].astype(float)
 # Vertical breaklines are exact constraints. On each dry patch, penalize changes of the two one-sided planar derivatives, not differences of height. Any tilted plane costs zero.
 n=len(v);e=np.vstack([np.roll(a,t,axis=1)for t in range(3)]);k=e[:,:2].astype('i8');key=k.min(1)*n+k.max(1);order=key.argsort();ok=np.flatnonzero(np.diff(key[order])==0);p1,p2=order[ok],order[ok+1];assert np.array_equal(e[p1,:2],e[p2,1::-1]);ix=np.column_stack((e[p1],e[p2,2]));x=v[ix,:2].astype(float);u=x[:,1]-x[:,0];w=x[:,2:]-x[:,0,None];L=np.linalg.norm(u,axis=1);u/=L[:,None];h=np.abs(u[:,0,None]*w[:,:,1]-u[:,1,None]*w[:,:,0]);safe=(h.min(1)>.04)&(L<1.6)&(h.max(1)<1.5);ix=ix[safe];u=u[safe];w=w[safe];L=L[safe];h=h[safe];t0=np.einsum('ij,ikj->ik',u,w)/L[:,None];weight=np.column_stack((((t0-1)/h).sum(1),(-t0/h).sum(1),1/h));weight*=np.sqrt(L[:,None]*h.mean(1)[:,None]);del x,w,t0,e,order,key,k,p1,p2,ok
 J=sp.csr_matrix((weight.ravel(),ix.ravel(),np.arange(len(ix)+1)*4),shape=(len(ix),n));A=J.T.tocsr();drift=np.any(base[:,:2]!=v[:,:2],axis=1);near=np.zeros(n,bool);near[f[drift[f].any(1)]]=True;high=np.where(near,Z,b0);low=b0-.094999;low=np.minimum(Z,low);high=np.maximum(Z,high);high[fixed]=Z[fixed];low[fixed]=Z[fixed];
 # Pseudo-Huber loss: small slope changes should not take on a large share of an isolated cliff residual.
 # Bound each step by a diagonal majorizer of the fixed quadratic energy. Never consult image scores when solving.
 beta=.14;step=1/(np.asarray(abs(A)@np.abs(weight).sum(1)).ravel()+beta);x=Z.copy();w=x.copy();mom=1.
 for i in range(56):
  res=J@w;res/=np.hypot(1,res/.025);nextx=np.clip(w-step*(A@res+beta*(w-Z)),low,high);mu=(1+np.sqrt(1+4*mom*mom))*.5;w=nextx+((mom-1)/mu)*(nextx-x);x,mom=nextx,mu
 out=v.copy();out[:,2]=x;assert np.array_equal(out[fixed],v[fixed]);p0,p1=np.abs(J@Z),np.abs(J@out[:,2]);targets={}
 for r in R:
  if r['site']!=s or r['key'] not in ('car','shore','riser','shoal','natural'):continue
  inside=np.linalg.norm(v[:,:2]-r['xyz'][:2],axis=1)<r['width']*.55;k=inside[ix].all(1);targets[r['key']]=dict(n=int(k.sum()),before=float(np.sqrt(np.mean(p0[k]**2))),after=float(np.sqrt(np.mean(p1[k]**2))),p90_before=float(np.quantile(p0[k],.9)),p90_after=float(np.quantile(p1[k],.9)))
 z=topology(out,f);assert z['single_sheet'] and not any(z[k]for k in ('self_intersections','nonmanifold_vertices','degenerate_faces'));np.savez_compressed(d/'surface.npz',v=out,f=f,changed=(out[:,2]!=Z)[f].any(1));a=dict(source=sha(p),out=sha(d/'surface.npz'),fixed_ok=np.array_equal(out[fixed],v[fixed]),terrain_pinned=np.array_equal(out[f[side|wet]],v[f[side|wet]]),bounded=bool(np.max(abs(out[:,2]-b0))<.0951 and np.all(out[:,2]<=b0)and np.all(out[near,2]<=Z[near])),no_inversion=np.array_equal(out[:,:2],v[:,:2]),topology=z,targets=targets,before=float(np.sqrt(np.mean(p0**2))),after=float(np.sqrt(np.mean(p1**2))),n=len(p1),changed=int((out[:,2]!=Z).sum()),fixed=int(fixed.sum()),script=sha(__file__));save(d/'metrics.json',a);print('FAIR',s,a['changed'],a['before'],a['after'],flush=True)
for s in sys.argv[2:]:apply(s)
