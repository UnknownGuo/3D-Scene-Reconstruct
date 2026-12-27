"""Mark the complete batch. Deep post-export tests are independently written by verify_all.py."""
from support import *
from reference import pairhits
def receipt(s,root=OUT):
 hs=Surface(s);qa=root.parent/'qa'
 cv=load(qa/(s+'_cars.json'));tv=load(qa/(s+'_trees.json'));d,z=raw(s)
 need={};kinds=Counter()
 for typ,src in [('T',tv['objects']),('V',cv['cars'])]:
  assert {oid(x)for x in rows(d,typ)}==set(src)
 for k,q in cv['cars'].items():need.update({i:'vehicle' for i in q['ids']})
 for k,q in tv['objects'].items():need.update({i['id']:i['kind'] for i in q['parts']})
 for q in load('bridges.json'):
  if q['site']!=s:continue
  b=load(qa/(s+'_bridge.json'))
  assert hs.version==b['terrain_sha']
  need[b['bridge']]='bridge'
  for x in b['piers']:need[x['oid']]='pier'
 assert len(need)==len(list((root/s).glob('*.npz')))
 assert tv['summary']['terrain_sha']==cv['summary']['source']['terrain_sha']==hs.version
 assert cv['summary']['source']['library_sha']==sha(lib/'manifest.json')
 assert not tv['summary']['failures']
 candidates=[dict(name=x['name'],key=x['key'],classification=x['props'].get('cls'),status=x['props'].get('status'))for x in d['objects'] if re.match('[TV][0-9]',x['name']) and '.candidate' in x['name']]
 dump(qa/(s+'_alternates.json'),dict(source_sha=d['sha256'],excluded_primary_reason='candidate-only source layer',records=candidates))
 checks=[];vforms={};all_cars={};assets={}
 for n,kind in need.items():
  p=root/s/(n+'.npz');m=exchange.read(p,True)
  assert m['site']==s and m['oid']==n and m['kind']==kind
  a=m['v'].astype('f');f=m['f']
  stats=verify(a,f)
  if kind=='vehicle':
   t=m['meta']['template'];i=m['meta']['part_index'];q=m['meta']['assembly']
   if t not in assets:assets[t]=template(t)
   x,y=assets[t][i]
   assert np.array_equal(f,y) and np.max(abs(m['v']-world(x,m['transform'])))<1e-9
   assert m['prototype']==f'Vehicle_{t}_P{i}'
   assert np.all(m['mat']==exchange.MAT.index('metal' if i==0 else 'rubber'))
   vforms.setdefault(q,[]).append((a.astype(float),f))
  kinds[kind]+=1
  checks.append(dict(id=n,kind=kind,sha256=sha(p),faces=len(f),vertices=len(a)))
 for k,parts in vforms.items():
  v,f=stack(parts);verify(v,f)
  all_cars[k]=v[f]
 pairs=pairhits(all_cars)
 assert not pairs
 branches={}
 for path in BRANCHES:
  if not (path/s/'ready.json').exists():continue
  ctx=Context(collection(path/s))
  events={k:h for k,t in all_cars.items() if(h:=ctx.overlaps(t))}
  branches[str(path.relative_to(P))]=dict(receipt=sha(path/s/'ready.json'),vehicle_hits=events)
 assert not any(x['vehicle_hits'] for x in branches.values()),branches
 issues=dict(vehicle=cv['summary']['problem_counts'],vegetation=tv['summary']['issue_counts'])
 print(s,'objects',kinds,'issues',issues,'vehicle-wall',branches,flush=True)
 q=dict(site=s,kind='objects',n=len(checks),counts=kinds,source_sha=d['sha256'],terrain_sha=hs.version,
      library_sha=sha(lib/'manifest.json'),single_float_CGAL_closed_no_intersection=True,
      source_candidates=len(candidates),cars=cv['summary']['n'],trees=tv['summary']['n'],
      assemblies={'car_pairs':pairs,'car_vs_wall':branches},warnings=issues,objects=checks)
 dump(root/s/'ready.json',q)
if __name__=='__main__':
 for s in sys.argv[1:]or SITES:receipt(s)
