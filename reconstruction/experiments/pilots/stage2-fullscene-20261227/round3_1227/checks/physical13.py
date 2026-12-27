from core import *
from pathlib import Path
from rtmodel import readmesh,FACETS,digest
from functools import lru_cache
import numpy as np,ctypes,trimesh,sys,math
from scipy.spatial import cKDTree
from collections import Counter,defaultdict
X=Path(__file__).resolve().parents[1];D=X/'review11';H=X/'checks/intersect8.so';f=ctypes.CDLL(str(H)).clash;f.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_int];f.restype=ctypes.c_int

def collide(a,b,segment=False):
 a=np.ascontiguousarray(a,'d');b=np.ascontiguousarray(b,'d')
 if len(a)==0 or len(b)==0:raise ValueError('empty mesh')
 assert (a.shape==(2,3) if segment else a.shape[1:]==(3,3))and b.shape[1:]==(3,3)
 h=f(a.ctypes.data,0 if segment else len(a),b.ctypes.data,len(b));assert h in [0,1];return bool(h)

def parts(t):
 a=trimesh.Trimesh(vertices=t.reshape(-1,3),faces=np.arange(t.size//3).reshape(-1,3),process=False);a.merge_vertices(digits_vertex=7);return a.split(only_watertight=False,repair=False)

IN=X/'checks/inside11.so';fn=ctypes.CDLL(str(IN)).inbody;fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int];fn.restype=ctypes.c_int
def inside(a,b):
 for outer in b:
  if not outer.is_watertight:continue
  t=np.ascontiguousarray(outer.triangles,'d')
  for component in a:
   if np.any(component.bounds[0]<outer.bounds[0]) or np.any(component.bounds[1]>outer.bounds[1]):continue
   pt=np.ascontiguousarray(component.vertices[0],'d');side=fn(pt.ctypes.data,t.ctypes.data,len(t));assert side in (0,1),side
   if side==1:return True
 return False
u=trimesh.creation.box().triangles.copy();b=u*.4;probe={'nested':not collide(u,b) and inside(parts(b),parts(u)),'reverse':not inside(parts(u),parts(b)),'intersect':collide(u,u),'separate':not collide(u,b+3) and not inside(parts(b+3),parts(u)),'empty_rejected':False}
try:collide(u[:0],u)
except ValueError:probe['empty_rejected']=True
assert all(probe.values())
def tile(s,g,foot):
 origin=g['bounds'][:2];ix,iy=np.floor((foot[:2]-origin)*2).astype(int);w=32;xi=np.arange(ix-w,ix+w+1);yi=np.arange(iy-w,iy+w+1);h=g['cells'];m=np.full((len(yi),len(xi)),2,dtype='u1');xx=(xi>=0)&(xi<h.shape[1]);yy=(yi>=0)&(yi<h.shape[0]);m[np.ix_(yy,xx)]=h[np.ix_(yi[yy],xi[xx])];return dict(map=[''.join(map(str,a))for a in m[::-1]],base=(origin+.5*np.array([xi[0],yi[0]])-foot[:2]).tolist(),map_hash=g['sha'])

def run(s,scope,base,table,roster,grid):
 d=X/'stem13'/s;R=d/scope;mp=R/'manifest.json';m=load(mp);old=X/'joined8'/s;plan=old/'patches'/('uniform.json'if '/'in scope else 'plan.json');patch=load(plan);assert m['aligned_from']==sha(old/scope/'manifest.json');assert m['bundle']['display']==sha(d/'model.blend') and m['bundle']['delta']==sha(d/'delta.json');assert sha(mp)==load(R.parent/'load_options.json')['manifest_sha256']==load(R.parent/'rt_check.json')['file_sha256']['manifest.json'];assert m['bundle']['patch']==sha(plan);assert m['face_hash']==sha(R/'faces.bin')and m['terrain_index_sha256']==sha(R/'topology/surface.npz');assert len(m['split_entities'])==len({t['id']for t in patch['assignments'] if t['material']!='concrete'}) or ('/'in scope and not m['split_entities']);out=base['scope'][scope]=dict(manifest=sha(mp),before=m['aligned_from'],linked_patch=sha(plan),original_pointer=m['bundle']['patch'],correction=sha(plan)!=m['bundle']['patch'],display=sha(d/'model.blend'),delta=sha(d/'delta.json'),hits=0,disagreements=[],clashes=[],contains=[],events=[],mesh_inventory={},checked=[],stem_hits=[],empty_meshes=[],control=all(probe.values()),rays={},tested_solids=0,unclosed=0,seen_materials={},observed_center=0,grounding=[],case_hash=sha(d/'geometry.json'))
 sel=load(d/'geometry.json')['selected'];assert set(table)=={k for k,v in sel.items()if v=='lamp'}
 for rec in m['objects']:
  k=rec['id'];v0,f0=readmesh(R/rec['mesh']);out['mesh_inventory'][k]=[len(v0),len(f0)];assert rec['faces']==len(f0)
  if not len(v0)or not len(f0):out['empty_meshes'].append(k)
 assert not out['empty_meshes'];assert len(out['mesh_inventory'])==m['object_count']
 if not sel:return
 obj={r['id']:r for r in m['objects']if r['kind']!='terrain'};keys=list(obj);boxes=np.array([o['bbox_m']for o in obj.values()]);by=defaultdict(list)
 for k,z in obj.items():by[z['entity']].append(k)
 @lru_cache(maxsize=96)
 def mesh(k):
  o=obj[k];v,a=readmesh(R/o['mesh']);assert digest(v)==o['xyz_sha256'] and digest(a)==o['tri_sha256'];assert len(a)>0 and len(v)>0;assert np.allclose([v.min(0),v.max(0)],o['bbox_m'],rtol=0,atol=1e-4);return v,a
 def targets(lo,hi):return [keys[i]for i in np.flatnonzero(np.all((boxes[:,0]<=hi)&(boxes[:,1]>=lo),axis=1))]
 def overlap(q,lo,hi):return q[((q.min(1)<=hi)&(q.max(1)>=lo)).all(1)]
 V,F=readmesh(R/m['terrain']['file']);T=V[F];bank=np.memmap(R/'faces.bin',mode='r',dtype=FACETS);idx=np.load(R/'topology/surface.npz');label=idx['material'];ev=idx['evidence'];seen=np.zeros(len(F),'u1')
 for om in m['objects']:
  if om['kind']!='terrain':continue
  k=om['id'];ii=idx[k+'_faces'];v,a=readmesh(R/om['mesh']);q=bank[om['face_start']:om['face_start']+om['faces']];assert np.array_equal(v[a],T[ii]) and np.array_equal(q['material'],label[ii]) and np.array_equal(q['evidence'],ev[ii])and np.all(label[ii]==m['material_names'].index(om['material']));seen[ii]+=1
 assert np.all(seen==1);lo=T.min(1);hi=T.max(1);mid=(lo+hi)*.5;L=np.flatnonzero((hi-lo).max(1)>6.);tree=cKDTree(mid[:,:2]);stags=Counter();print('SCOPE',s,scope,len(F),len(table),flush=True)
 def subset(p,r):
  ix=np.union1d(tree.query_ball_point((p+r)*.5,3.001+np.max(r-p)*.5,p=np.inf),L).astype(int);return ix[((lo[ix,:2]<=r)&(hi[ix,:2]>=p)).all(1)]
 def vertical(x):
  ix=subset(x-.00001,x+.00001);g=T[ix].astype(float);ab=g[:,1]-g[:,0];ac=g[:,2]-g[:,0];n=np.cross(ab,ac);sel=n[:,2]>1e-10;n=n[sel];g=g[sel];ix=ix[sel];M=(g[:,1:,:2]-g[:,0:1,:2]).transpose((0,2,1));a,b=(np.linalg.inv(M)@(x-g[:,0,:2])[:,:,None])[:,:,0].T;ok=(a>=-1e-8)&(b>=-1e-8)&(a+b<=1+1e-8);z=g[:,0,2]+a*(g[:,1,2]-g[:,0,2])+b*(g[:,2,2]-g[:,0,2]);assert ok.any(),(s,k,x);j=np.argmax(np.where(ok,z,-np.inf));l=ix[j];return int(l),float(z[j]),float(n[j,2]/np.linalg.norm(n[j])),m['material_names'][label[l]],m['source_labels'][ev[l]]
 for k in sorted(sel):
  out['checked'].append(k)
  v,faces=mesh(k);q=v[faces];a,b=v.min(0)-.0001,v.max(0)+.0001;others={obj[w]['entity'] for w in targets(a,b) if w!=k};pp=parts(q) if others else [];assert all(c.is_watertight for c in pp)
  for who in others:
   same_tree=sel[k]=='canopy' and m['entities'][who]['kind']=='trunk' and m['entities'][who]['meta'].get('parent')==k
   body=np.concatenate([v0[f0]for w in by[who]for v0,f0 in [mesh(w)]]);near=overlap(body,a,b)
   if len(near)and collide(q,near):out['stem_hits' if same_tree else 'clashes'].append([k,who]);continue
   parts_b=parts(body);out['tested_solids']+=1;out['unclosed']+=sum(not o.is_watertight for o in parts_b)
   if inside(pp,parts_b) or inside(parts_b,pp):out['contains'].append([k,who])
  if sel[k]!='lamp':continue
  t=table[k]
  foot=np.array(roster[k]['feet_xyz'][0]);scale=float(roster[k]['evidence']['fit']['scale']);assert np.allclose(t['foot_world'],foot);road=t['road'];n=np.asarray(road['normal']);tg=np.asarray(road['tangent']);x=v.astype(float);zz=x[:,2].max();down=(zz-x[:,2])/scale;rim=x[(down>.29)&(down<.39),:2];top=(rim.min(0)+rim.max(0))/2;source=np.r_[top+.21*scale*n,zz-.54*scale];oe=float(np.max(np.abs(source-t['test_origin'])));lateral=min(.18*road['width'],1);ok=[];traces=[];zerr=[]
  for j,(i0,j0) in enumerate(((0.,0.),(0.,1.25),(0.,-1.25),(lateral,0.),(-lateral,0.))):
   xy=foot[:2]+(road['distance']+i0)*n+j0*tg;ii,z,nz,material,level=vertical(xy);original=t['rays'][j];end=np.r_[xy,z+.07];seg=np.stack([source,end]);wall=[];minp=seg.min(0)-1.e-4;maxp=seg.max(0)+1.e-4
   for w in targets(minp,maxp):
    u,f0=mesh(w);near=overlap(u[f0],minp,maxp)
    if len(near)and collide(seg,near,True):wall.append(w)
   near=overlap(T[subset(minp[:2],maxp[:2])],minp,maxp)
   if len(near)and collide(seg,near,True):wall.append('Terrain')
   valid=bool(material=='asphalt'and level in ('observed','inferred')and nz>.90 and source[2]>end[2]+1.);clear=valid and not wall;ok.append(clear);stags[level]+=1;out['observed_center']+=int(j==0 and level=='observed');zerr.append(abs(z-original['xyz'][2]));out['hits']+=1
   ref=original['obstacle'];blocked=sorted({obj[i]['entity'] if i in obj else i for i in wall});expect=([k if ref=='self_intercept' else ref]if ref else []);dx=float(np.max(np.abs(xy-original['xyz'][:2])));same_tri=ii==original['face'];same_block=(blocked if valid else [])==expect;event=dict(lamp=k,point=j,clear=clear,valid=valid,xy_error=dx,same_triangle=same_tri,same_blocker=same_block,different_source=level!=original['ground_source'],face=ii,display_face=original['face'],geometric=level,display=original['ground_source'],expected=expect,blocked=blocked);out['events'].append(event)
   if not same_tri or not same_block or dx>=1e-4 or clear!=original['clear']or (material=='asphalt')!=original['asphalt'] or abs(nz-original['nz'])>.001 or abs(z-original['xyz'][2])>.0005:out['disagreements'].append([k,j,ii,original['face'],material,nz,level,clear,wall])
   traces.append(dict(xy=(xy-foot[:2]).tolist(),height=z,nz=nz,triangle=ii,material=material,geometric=level,visual=original['ground_source'],valid=valid,block=wall,clear=clear))
  out['rays'][k]=ok;out['grounding'].append(dict(id=k,measured=traces,source=source.tolist(),zerror=max(zerr),origin_error=oe));info=dict(**tile(s,grid,foot),source=(source-foot).tolist(),relative_top=(top-foot[:2]).tolist(),width=road['width'],run=road['run_m'],distance=road['distance'],tangent=tg.tolist(),normal=n.tolist(),near=road['near'],coverage=road['coverage'],points=traces,zerror=max(zerr),origin_error=oe,test=ok)
  if scope=='rt':base['maps'][k]=info
  else:assert base['maps'][k]==info,(s,k,'layers disagree')
 out['seen_materials']=dict(stags);print('VERIFIED',s,scope,out['hits'],len(out['disagreements']),len(out['clashes']),len(out['contains']),out['tested_solids'],out['unclosed'],flush=True)

def main(s):
 d=X/'stem13'/s;g=Path('ground_d/out',s);r=np.load(g/'review.npz');o=np.load(g/'Terrain.npz');z=json.loads(str(o['header']));grid=dict(bounds=r['bounds'],cells=(r['after']==z['materials'].index('asphalt')).astype('u1'),sha=sha(g/'review.npz'));q=load(d/'delta.json');items={t['id']:t for t in q['lamp']['records']if t['changed']};base=dict(site=s,display=sha(d/'model.blend'),delta=sha(d/'delta.json'),scope={},recheck=sha(__file__),predicate=sha(H),maps={},solid=sha(IN),control=probe);roster={z['id']:z for z in load(Path('seat_v5',s,'patch.json'))['extras']};
 for side in ['rt','welded/rt']:run(s,side,base,items,roster,grid)
 base['inputs']=sha(d/'verdict.json');assert not (d/'physical.json').exists();save(d/'physical.json',base)
for s in sys.argv[1:]:main(s)