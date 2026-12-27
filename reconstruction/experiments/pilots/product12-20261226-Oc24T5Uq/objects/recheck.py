"""Test registered object packets against the effective building assembly without modifying either.
An exact triangle witness trumps containment. Test all components and both containment directions.
"""
from support import *
import argparse
side=C.CDLL(str(E/'inside.so'))
side.inside.argtypes=[dp,ci,ip,ci,dp,ci];side.inside.restype=ci
side.witness.argtypes=[dp,ci,dp,ci,ip];side.witness.restype=ci
def enclosed(v,f,other,b):
 # Include every vertex (each connected component) that may lie inside.
 pick=np.flatnonzero(((other>=b[0])&(other<=b[1])).all(1))
 if not pick.size:return None
 ret=side.inside(dv(v),len(v),iv(f),len(f),dv(other[pick]),len(pick))
 if ret<0:raise ValueError('containment requires a closed, consistently oriented mesh')
 return int(pick[ret-1]) if ret>0 else None
def tri_box(t,b):
 return np.flatnonzero(((t.max(1)>=b[0])&(t.min(1)<=b[1])).all(1))
def collide(a,b):
 v,f=a;w,g=b
 x=BBox(v);y=BBox(w)
 if far(x,y):return None
 A=v[f];B=w[g];p=tri_box(A,y);q=tri_box(B,x)
 if len(p) and len(q) and hit(A[p],B[q]):
  pair=np.zeros(2,dtype='i')
  i=side.witness(dv(A[p]),len(p),dv(B[q]),len(q),pair)
  assert i==1,i
  j,k=int(p[pair[0]]),int(q[pair[1]])
  return dict(relation='facets_intersect_or_touch',object_face=j,context_face=k,
              object_triangle=A[j],context_triangle=B[k])
 j=enclosed(w,g,v,y)
 if j is not None:return dict(relation='object_in_context',object_vertex=j,point=v[j])
 k=enclosed(v,f,w,x)
 if k is not None:return dict(relation='context_in_object',context_vertex=k,point=w[k])
 return None
def meshdata(d,f32):
 v=d['v'].astype('f') if f32 else d['v']
 return dv(v),iv(d['f'])
def inventory(folder,site,force):
 rpath=folder/site/'ready.json'
 if not rpath.exists():raise FileNotFoundError('missing ready '+str(rpath))
 blob=load(rpath)
 if blob.get('site',site)!=site:raise ValueError('site mismatch '+str(rpath))
 files={p.stem:p for p in sorted(rpath.parent.glob('*.npz')) if not p.name.startswith('.')}
 rows=blob.get('objects',[])
 if isinstance(rows,list) and (force or rows) and all(isinstance(x,dict) and 'id'in x for x in rows):
  assert len(files)==len(rows) and set(files)=={x['id']for x in rows},('manifest discrepancy',rpath)
  for x in rows:
   if force and 'sha256'not in x:raise ValueError('missing packet hash '+str(rpath))
   if 'sha256'in x:assert sha(files[x['id']])==x['sha256'],(rpath,x['id'])
 elif force:raise ValueError('missing inventory '+str(rpath))
 return files,sha(rpath)
def merge(left,right):
 unknown=sorted(set(right)-set(left))
 if unknown:raise ValueError('unexpected new IDs '+str(unknown))
 return {**left,**right}
def checked(path,site,key):
 d=exchange.read(path,True)
 assert d['site']==site and d['oid']==key
 return d
def examine(site,base,addition):
 original,base_sha=inventory(base,site,True)
 objects,object_sha=inventory(OUT,site,True)
 lod,lod_sha=inventory(addition,site,True)if addition else ({},None)
 terrain={str(k.relative_to(P)):load(k/site/'ready.json').get('terrain_sha') for k in [base,OUT,addition] if k is not None}
 if len(set(v for v in terrain.values()if v))>1:raise ValueError('terrain version mismatch '+str(terrain))
 active=merge(original,lod)
 target={k:checked(p,site,k)for k,p in active.items()}
 context=[];keys=[];foot=[]
 for key,row in target.items():
  meshes=[meshdata(row,q)for q in (False,True)]
  for v,f in meshes:verify(v,f)
  context.append(meshes)
  b=BBox(np.vstack([m[0] for m in meshes]));keys.append(key)
  foot.append(sh.box(*b[0,:2],*b[1,:2]))
 index=sh.STRtree(foot);hits=[];observed=Counter();pairs=0
 for key,p in objects.items():
  row=checked(p,site,key);observed[row['kind']]+=1
  a=meshdata(row,False);b=meshdata(row,True)
  bb=BBox(np.vstack((a[0],b[0])))
  candidates=sorted(index.query(sh.box(*bb[0,:2],*bb[1,:2])))
  for i in candidates:
   name=keys[i];pairs+=1
   witnesses={}
   for mode,part,vs in zip(('world_f64','world_f32'),(a,b),context[i]):
    h=collide(part,vs)
    if h:witnesses[mode]=h
   if witnesses:hits.append(dict(context=name,replacement=name in lod,context_kind=target[name]['kind'],
     assembly=row['meta'].get('assembly',key),part=key,kind=row['kind'],witnesses=witnesses))
 assert sha(base/site/'ready.json')==base_sha and sha(OUT/site/'ready.json')==object_sha
 if addition:assert sha(addition/site/'ready.json')==lod_sha
 result=dict(site=site,terrain_declarations=terrain,source_base=base_sha,source_objects=object_sha,source_replacement=lod_sha,
   replacements={k:sha(p)for k,p in lod.items()},effective_context=len(active),object_parts=len(objects),
   object_kinds=observed,pairs_total=len(active)*len(objects),pairs_after_xy_bbox=pairs,
   affected_base=sorted({h['context']for h in hits if not h['replacement']}),
   affected_replacements=sorted({h['context']for h in hits if h['replacement']}),hits=hits)
 print(site,'context',len(active),'replacement',len(lod),'parts',len(objects),'base IDs',result['affected_base'],
   'affected replacements',result['affected_replacements'],'pairs',len(hits),flush=True)
 return result
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('name');p.add_argument('sites',nargs='*')
 p.add_argument('--base',type=Path,default=P/'buildings/release_base/base')
 p.add_argument('--overlay',type=Path,default=P/'buildings/lod22')
 p.add_argument('--base-only',action='store_true')
 args=p.parse_args();sites=args.sites or SITES
 if not re.fullmatch('[A-Za-z0-9_-]{1,48}',args.name):p.error('use a new run name')
 if set(sites)-set(SITES) or len(set(sites))!=len(sites):p.error('bad site selection')
 dest=E/'qa/cross'/args.name
 base=args.base.resolve();extra=None if args.base_only else args.overlay.resolve()
 for q in [base,extra]:
  if q is not None and (P not in q.parents):raise ValueError('path must be under P')
 dest.mkdir(exist_ok=False,parents=True)
 table=dict(base=str(base.relative_to(P)),overlay=str(extra.relative_to(P))if extra else None,
            mode='all registered objects × effective context, exact-predicate float32 and float64',
            sites={},errors={})
 for site in sites:
  try:
   d=examine(site,base,extra)
   dump(dest/(site+'.json'),d)
   table['sites'][site]={k:d[k]for k in ['effective_context','object_parts','pairs_total','pairs_after_xy_bbox','affected_base','affected_replacements']}
   table['sites'][site].update(replacements=len(d['replacements']),hits=len(d['hits']))
  except Exception as err:
   import traceback
   table['errors'][site]=dict(error=repr(err),trace=traceback.format_exc())
   print(site,repr(err),flush=True)
  dump(dest/'progress.json',table)
 table['complete']=len(table['sites'])==len(sites)and not table['errors']
 table['clear']=table['complete']and all(d['hits']==0 for d in table['sites'].values())
 dump(dest/'summary.json',table)
 print('result',dest,'complete',table['complete'],'clear',table['clear'])
 return 0 if table['clear'] else (1 if table['complete'] else 2)
if __name__=='__main__':sys.exit(main())
