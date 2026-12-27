"""Inferred display surface. 2026-10 Lishui: bounded DTM smoothing and land classes, independently.
Uses D5 connected top/wall sheet. No decimation, supports at old coordinates; each dry breakline
moves in plan as a single rail including all incident faces. Never touches the D5 RT package.
"""
from pathlib import Path
import sys,os,hashlib,json,math,time
import numpy as np,cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from test_real import signed,stamp
cv2.setNumThreads(1)
X=Path(__file__).resolve().parents[1];B=X.parent/'round2';sys.path.insert(0,str(B/'ground_d'))
from core import P,sha,load,save
from geometry import topology
from rtmodel import readmesh

def curvature(x,links):
 a,b=links.T;ctr=np.r_[a,b];nbr=np.r_[b,a];i=np.argsort(ctr);c=ctr[i];ok=np.bincount(c,minlength=len(x))[c]==2;p=c[ok][::2];u,w=nbr[i][ok].reshape(-1,2).T
 def measure(y):
  d=y[u]-y[p];e=y[w]-y[p];cor=np.sum(d*e,axis=1)/np.maximum(np.linalg.norm(d,axis=1)*np.linalg.norm(e,axis=1),1e-14);t=np.degrees(np.arccos(np.clip(-cor,-1,1)));return dict(n=len(t),ge75=int(np.sum(t>=75)),p90=float(np.quantile(t,.9)),mean=float(t.mean()))
 return p,u,w,measure

def wall_curve(v,f,side,fixed):
 # Collapse in XY only for solving; duplicate vertices on the low and high sides stay distinct in 3D.
 corners=np.unique(f[side]);xy,rev=np.unique(v[corners,:2],axis=0,return_inverse=True);index=np.full(len(v),-1,'i4');index[corners]=rev.ravel();ix=index[f[side]];links=np.unique(np.c_[ix.min(1),ix.max(1)],axis=0);assert (links[:,0]<links[:,1]).all()
 free=np.ones(len(xy),bool);free[index[corners[fixed[corners]]]]=False
 orig=xy.astype('f8');x=orig.copy();p,u,w,measure=curvature(orig,links);ok=free[p];p,u,w=p[ok],u[ok],w[ok]
 for j in range(6):
  a=x[u]-x[p];b=x[w]-x[p];l=np.linalg.norm(a,axis=1);r=np.linalg.norm(b,axis=1);m=(a*r[:,None]+b*l[:,None])/(l+r)[:,None];move=x[p]+.67*m-orig[p];x[p]=orig[p]+move*np.minimum(1.,.185/np.maximum(1.e-10,np.linalg.norm(move,axis=1)))[:,None]
 # Same plan position for every member of an edge; backtrack only incident bad triangles.
 pool=np.flatnonzero((~side)&np.any(index[f]>=0,axis=1));tri=f[pool];area=signed(v,tri);new=v.copy()
 for j in range(22):
  # For a vertical face the normal points to the low side. Don't allow any member of a vertical stack to move into it.
  # Limit in storage precision as well; distinct vertices at the same XY must remain a single rail.
  proposal=x.astype('f4');nx=np.cross(*np.diff(v[f[side]].astype('f8'),axis=1).transpose(1,0,2))[:,:2]
  motion=proposal[ix].astype('f8')-orig[ix];incursion=(np.sum(motion*nx[:,None],axis=2)>0.0);viol=np.unique(ix[incursion]);x[viol]=orig[viol]
  new[corners,:2]=x[rev.ravel()];bad=signed(new,tri)<np.maximum(area*.45,1e-10)
  if not bad.any():break
  ids=np.unique(index[tri[bad]]);ids=ids[ids>=0];x[ids]=orig[ids]+(x[ids]-orig[ids])*(.5 if j<15 else 0.)
 else:raise AssertionError('backtrack failed')
 assert np.all(signed(new,f[side])==0)
 return new,dict(segments=len(links),moved_xy_nodes=int(np.any(orig!=x.astype('f4'),axis=1).sum()),before=measure(orig),after=measure(x.astype('f4').astype('f8')))

def surface_z(v,f,wet,side,fixed,z,origin,cells):
 # Heights come from D5 surface samples, not from the smoothed class field. Never borrow water values.
 dry=~cells
 if cells.any():z=z[tuple(ndi.distance_transform_edt(cells,return_indices=True,return_distances=False))]
 med=ndi.median_filter(z,3,mode='nearest');low=ndi.gaussian_filter(med,1.6,mode='nearest');hi=ndi.maximum_filter(z,3)-ndi.minimum_filter(z,3)
 block=fixed.copy();block[f[side]]=True
 # Do not infer across a steep or ambiguous jump. Maximum perturbation is a design limit, NOT an accuracy claim.
 ok=np.flatnonzero(~block);yx=((v[ok,:2].astype('f8')-origin)*2.-.5)[:,::-1].T
 at=lambda grid:ndi.map_coordinates(grid,yx,order=1,mode='nearest')
 pred=at(low);span=at(hi);gap=pred-v[ok,2];influence=(1./(1.+(span/.58)**4))*(1./(1.+(gap/.22)**4))
 dz=np.clip(.89*gap*influence,-.095,0.);dz[np.abs(dz)<.0007]=0;v[ok,2]+=dz.astype('f4');return dict(changed=int(np.count_nonzero(dz)),median_abs_m=round(float(np.median(abs(dz))),6),p95_abs_m=round(float(np.percentile(abs(dz),95)),6))

def field(s,m,lib,names,path):
 # 3x3 posterior vote. Fill dry-side chromatic context, never reclassify a wet face.
 wet=m==names.index('water');d=m.copy();H,W=m.shape
 if wet.any():d=d[tuple(ndi.distance_transform_edt(wet,return_indices=True,return_distances=False))]
 k=np.unique(d);w=np.stack([ndi.uniform_filter((d==a).astype('f4'),3)for a in k]);dominant=k[np.argmax(w,axis=0)];peak=w.max(axis=0);use=(peak>=.56)&(d!=dominant)
 # Preserve thin, line-like objects where both opposing neighbours agree with the centre.
 stable=np.zeros(d.shape,'?')
 for a,b in [(0,1),(1,0),(1,1),(1,-1)]:stable|=(d==np.roll(d,(a,b),(0,1)))&(d==np.roll(d,(-a,-b),(0,1)))
 use&=~stable;d[use]=dominant[use];del w
 # Contour interpolation: bicubic support fields, sharpened into a short transition at the interface.
 scale=4 if H*W<1000000 else 2;W2,H2=W*scale,H*scale;rgb=np.zeros((H2,W2,3),'f4');den=np.zeros((H2,W2),'f4');
 for a in k:
  v=ndi.gaussian_filter((d==a).astype('f4'),sigma=1.04,mode='nearest');z=cv2.resize(v,(W2,H2),interpolation=cv2.INTER_CUBIC);np.clip(z,0,1,out=z);np.power(z,5.0,out=z);den+=z;color=bytes.fromhex(lib[names[a]]['srgb'])
  for i in range(3):rgb[:,:,i]+=z*color[i]
 assert np.all(den>0);pic=np.rint(rgb/den[:,:,None]).astype('u1');assert cv2.imwrite(str(path),pic[::-1,:,::-1]);return dict(classes=[names[i]for i in k],changed_dry=int((use&~wet).sum()),pixel_m=.5/scale,sha=sha(path))

def work(site,base):
 start=time.monotonic();src=B/'ground_d/out'/site;D=base/site;D.mkdir(parents=True,exist_ok=False);allz=np.load(src/'Terrain.npz');q=np.load(src/'review.npz');m=q['after'];lo=q['bounds'][:2];hi=q['bounds'][2:];assert np.allclose(m.shape[::-1],(hi-lo)*2);rt=B/'assembled_d5'/site/'rt';md=load(rt/'manifest.json');lib=load(rt/'materials.json')['materials'];names=md['material_names'];raw,f=readmesh(rt/md['terrain']['file']);assert np.array_equal(raw,allz['v'].astype('f4')) and np.array_equal(f,allz['f']);idx=q['parent_triangle']//2;lock=q['locked'].ravel();guard=idx<lock.size;guard[guard]=lock[idx[guard]];wet=allz['mat']==names.index('water');a=signed(raw,f);assert (a>=0).all();side=a==0
 fixed=np.any((raw[:,:2]==lo)|(raw[:,:2]==hi),axis=1);fixed[f[guard|wet|(allz['evidence']==0)]]=True
 # New D5 fixtures were seated after the D5 locks. Include the exact support region of each foot.
 extras=load(B/'seat_v5'/site/'patch.json')['extras'];feet=[p[:2]for x in extras for key in ['feet_xyz','contact_xy']for p in x.get(key,[])];
 if feet:
  tree=cKDTree(np.asarray(feet));
  for i in range(0,len(f),250000):
   ids=f[i:i+250000];t=raw[ids,:2];p=(t.max(axis=1)+t.min(axis=1))*.5;rad=np.linalg.norm(t.max(axis=1)-p,axis=1)+.55;dist=tree.query(p)[0];fixed[ids[dist<rad]]=True
 new,curves=wall_curve(raw,f,side,fixed);zinfo=surface_z(new,f,wet,side,fixed,np.load(src/'measure.npz')['round2_z'],lo,m==names.index('water'));new[new==0]=0.;assert np.array_equal(new[fixed],raw[fixed]);stats=topology(new,f);delta=np.any(new!=raw,axis=1);moved=np.any(delta[f],axis=1);assert not (moved&(wet|guard)).any();image=field(site,m,lib,names,D/'field.png');fieldfile=D/'interp.npz';np.savez_compressed(fieldfile,v=new,source=stamp(raw),faces=stamp(f),moved=moved,bounds=q['bounds'],vertical=side,fixed=fixed)
 ev=allz['evidence'].copy();ev[moved&(ev==0)]=1;header=json.loads(str(allz['header']));header['meta']['r3_display']={'inferred':True,'not_production':True,'base':sha(src/'Terrain.npz')};np.savez_compressed(D/'Terrain.npz',header=json.dumps(header,ensure_ascii=False),v=new.astype('f8'),f=f,groups=allz['groups'],mat=allz['mat'],evidence=ev,transform=allz['transform']);save(D/'ready.json',dict(sha256=sha(D/'Terrain.npz')))
 out=dict(site=site,algorithm=sha(__file__),source=sha(src/'Terrain.npz'),model=sha(rt.parent/'model.blend'),sha=sha(fieldfile),faces=len(f),vertices=len(raw),locked_faces=int(guard.sum()),wet_faces=int(wet.sum()),protected=int(fixed.sum()),changed_vertices=int(delta.sum()),changed_faces=int(moved.sum()),foot_refs=len(feet),step=curves,surface=zinfo,field=image,max_z=float(abs(new[:,2]-raw[:,2]).max()),max_xy=float(np.linalg.norm(new[:,:2]-raw[:,:2],axis=1).max()),topology=stats,seconds=round(time.monotonic()-start,2));save(D/'metrics.json',out);print(site,curves,zinfo,out['seconds'],flush=True)
if __name__=='__main__':
 for site in sys.argv[2:]:work(site,Path(sys.argv[1]))
