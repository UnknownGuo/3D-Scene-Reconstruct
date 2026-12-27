"""First opaque intersection at each pixel centre, full default-layer geometry.
Counts of pixel adjacency are view dependent. Projected occlusions are NOT material seams."""
from pathlib import Path
import json,os,bpy,hashlib,collections,time
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils import Vector
load=lambda f:json.loads(Path(f).read_text());sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
s=bpy.context.scene;bpy.context.window.view_layer=s.view_layers[0];vl=bpy.context.view_layer;vl.update();g=bpy.context.evaluated_depsgraph_get();site=s['site'];root=Path('private/clean5');out=Path('audit/visible7');out.mkdir(exist_ok=True);d=Path('ground_d/out')/site;T=d/'Terrain.npz';U=np.load(T);review=d/'review.npz';q=np.load(review);F=U['f'];V=U['v'];mat=U['mat'];lock=q['locked'];parent=q['parent_triangle']//2;above=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])[:,2]>0;locked=above&(parent<lock.size);locked[locked]=lock.ravel()[parent[locked]];h=sha(bpy.data.filepath);md=load(Path(bpy.data.filepath).parent/'rt/manifest.json');name=md['material_names'];assert h==load(Path(bpy.data.filepath).parent/'cold.json')['sha'];assert not np.any((~above)&(parent<lock.size));trigger=np.zeros(len(V),bool);trigger[F[~above].ravel()]=True;fixed=np.zeros(len(V),bool);fixed[F[locked].ravel()]=True;wet=np.zeros(len(V),bool);wet[F[mat==name.index('water')].ravel()]=True
for t in load(root/'registry.json'):
 key=t['key']
 if key not in ['shore','riser','car']or t['site']!=site:continue
 assert not(out/(key+'.json')).exists();st=time.monotonic();C=np.array(t['C']);K=np.array(t['K']);R=np.array(t['R']);W,H=t['size'];im=root/'after'/(key+'.png');a=load(im.with_suffix('.json'));assert a['model_sha']==h and a['pose_hash']==t['pose_hash'] and a['sha256']==sha(im) and a['registry_sha']==sha(root/'registry.json');vs=[];fs=[];ids=[];n=0;terrains=0;included=0
 for ob in vl.objects:
  if ob.type!='MESH' or ob.hide_render:continue
  o=ob.evaluated_get(g);me=o.data;world=np.array(o.matrix_world);island=o.get('stable_id')=='Terrain';terrains+=int(island);bb=np.asarray(o.bound_box,float)@world[:3,:3].T+world[:3,3];uv=(bb-C)@(K@R).T;z=uv[:,2]
  if not island and (np.all(z<0)or np.all(uv[:,0]<0)or np.all(uv[:,1]<0)or np.all(uv[:,0]>W*z)or np.all(uv[:,1]>H*z)):continue
  co=np.empty(3*len(me.vertices),'f4');me.vertices.foreach_get('co',co);v=co.reshape(-1,3)@world[:3,:3].T+world[:3,3];ii=np.empty(len(me.loops),'i4');me.loops.foreach_get('vertex_index',ii);f=ii.reshape(-1,3);assert len(f)==len(me.polygons)
  if island:
   assert np.array_equal(f,F) and np.array_equal(v,V.astype('f4'));m=np.zeros(len(f),'i4');me.attributes['radio_class'].data.foreach_get('value',m);assert np.array_equal(m,mat)
  ident=np.arange(len(f),dtype='i4') if island else np.full(len(f),-2,'i4');uv=(v-C)@(K@R).T;z=uv[:,2];keep=np.ones(len(f),bool)
  for mask in [z<=0,uv[:,0]<0,uv[:,1]<0,uv[:,0]>W*z,uv[:,1]>H*z]:keep&=~mask[f].all(1)
  if keep.any():
   subset=f[keep];p,j=np.unique(subset.ravel(),return_inverse=True);vs.append(v[p]);fs.append(j.reshape(-1,3)+n);ids.append(ident[keep]);n+=len(p);included+=1
 assert terrains==1;idx=np.concatenate(ids);bvh=BVHTree.FromPolygons(np.vstack(vs).tolist(),np.vstack(fs).tolist(),all_triangles=True);M=R.T@np.linalg.inv(K);origin=Vector(C);print('bvh',key,included,len(idx),flush=True);hit=np.full((H,W),-1,dtype='i4');row=np.stack([np.arange(W)+.5,np.ones(W),np.ones(W)],axis=1)
 for y in range(H):
  row[:,1]=y+.5;directions=row@M.T
  for x,direct in enumerate(directions.tolist()):
   j=bvh.ray_cast(origin,Vector(direct).normalized(),3000.)[2]
   if j is not None:hit[y,x]=idx[j]
 reasons=collections.Counter();pairs=collections.Counter();rules=['none','wet','riser','locked','near_riser','near_lock','near_water','free','occlusion'];overview={};
 for keydir,l,r in [('x',hit[:,:-1],hit[:,1:]),('y',hit[:-1],hit[1:])]:
  observed=(l>=0)&(r>=0)&(mat[l]!=mat[r]);p=l[observed];w=r[observed];faces=F[p];shared=(faces[:,:,None]==F[w][:,None,:]).any(2);adj=shared.sum(1)==2
  near=lambda mask:(mask[faces]&shared).any(1)
  j=np.select([~adj,(mat[p]==6)|(mat[w]==6),~above[p]|~above[w],locked[p]|locked[w],near(trigger),near(fixed),near(wet)],[8,1,2,3,4,5,6],default=7).astype('u1');arr=np.zeros(l.shape,dtype='u1');arr[observed]=j;overview[keydir]=arr;reasons.update(rules[b]for b in j);pairs.update('/'.join(sorted([name[x],name[y]]))for x,y in zip(mat[p],mat[w]));
 maskfile=out/(key+'.npz');np.savez_compressed(maskfile,hit=hit,**overview);proof=dict(site=site,key=key,code=sha(__file__),blend=h,image=sha(im),pose=t['pose_hash'],surface=sha(T),review=sha(review),map=sha(maskfile),objects=included,terrains=terrains,n=hit.size,miss=int((hit==-1).sum()),object=int((hit==-2).sum()),terrain=int((hit>=0).sum()),visible_breaks=sum(reasons.values()),reasons=dict(reasons),pairs=dict(pairs),order=rules,scope='4-neighbour transitions between visible Terrain materials only. Priority order: no shared edge/occlusion, water, riser, locked, near riser, near locked, near wet, free. No RGB inference.')
 f=out/(key+'.json');f.with_suffix('.tmp').write_text(json.dumps(proof,sort_keys=True));f.with_suffix('.tmp').replace(f);print('PROOF',key,proof['terrain'],dict(reasons),dict(pairs),round(time.monotonic()-st,2),flush=True)
