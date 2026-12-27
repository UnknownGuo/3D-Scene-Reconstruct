"""Isolated geometry production, cross-version comparison and optional replacement QA.
All output goes into a new directory. Existing baselines and inputs are always read-only.
"""
import base as cfg
from base import E,P,SITES,Path,load,dump,sha,np,os
import sys,argparse,traceback
def source(x,objects=False):
 p=Path(x);p=(p if p.is_absolute() else P/p).resolve()
 if P not in p.parents or not p.is_dir():raise ValueError('input directory must be an existing child of P: '+str(p))
 if objects and (p/'out').is_dir():p=p/'out'
 return p
def target(x):
 q=Path(x);q=(q if q.is_absolute() else E/'runs'/q).resolve()
 if E not in q.parents or (q.relative_to(E).parts[0] in ('out','frozen_code','library','qa','cache','first','second','stage','third','logs','replay')):raise ValueError('use a fresh directory under objects/runs or another unused child of objects')
 if q.exists():raise FileExistsError(q)
 return q
def describe(p):
 return str(p.relative_to(P))if p else None
def diff(site,old,new):
 import recheck
 before,oldsha=recheck.inventory(old,site,True);after,newsha=recheck.inventory(new,site,True)
 a=load(old/site/'ready.json');b=load(new/site/'ready.json')
 x={row['id']:row['sha256']for row in a['objects']};y={row['id']:row['sha256']for row in b['objects']}
 changes=sorted(k for k in set(x)&set(y)if x[k]!=y[k])
 result=dict(old=oldsha,new=newsha,old_terrain=a['terrain_sha'],new_terrain=b['terrain_sha'],
    same_library=a['library_sha']==b['library_sha'],same_source=a['source_sha']==b['source_sha'],
    expected=len(x),got=len(y),missing=sorted(set(x)-set(y)),added=sorted(set(y)-set(x)),different=changes,
    byte_match=x==y,identical_ready=oldsha==newsha,changed_objects={})
 for k in changes:
  first=recheck.checked(before[k],site,k);second=recheck.checked(after[k],site,k)
  v=first['v'];u=second['v']
  identical_topology=np.array_equal(first['f'],second['f']) and v.shape==u.shape
  delta=(u.min(0)+u.max(0)-v.min(0)-v.max(0))/2
  from mesh import vol
  volume_a=vol(v[first['f']]);volume_b=vol(u[second['f']])
  result['changed_objects'][k]=dict(before_volume_m3=volume_a,after_volume_m3=volume_b,
      net_volume_reduction_m3=volume_a-volume_b,retained_volume_fraction=volume_b/volume_a if volume_a>0 else None,
      dual_crop=second['meta'].get('dual_crop'),kind=second['kind'],before_sha=x[k],after_sha=y[k],
      bbox_midpoint_shift_m=delta,faces_before=len(first['f']),faces_after=len(second['f']),
      max_same_index_shift_m=float(np.linalg.norm(v-u,axis=1).max())if identical_topology else None,
      same_topology=identical_topology,
      same_categories=all(np.array_equal(first[k],second[k])for k in ('groups','mat','evidence')),
      geometry_equal=identical_topology and np.array_equal(v,u))
 metrics={}
 for root,name in [(old,'old'),(new,'new')]:
  file=root.parent/'qa/actual'/(site+'.json')
  if not file.is_file():metrics[name]=None;continue
  q=load(file)['summary']
  if q['manifest']!=sha(root/site/'ready.json'):raise ValueError('stale audit '+str(file))
  metrics[name]={k:q[k]for k in ('denominator','n_vehicles','n_wheeled','track_units','nominal_m','tire_and_track_m','crown_m',
      'max_extension_m','unattached','trunk_into_crown','movement_xy_m','car_pairs','car_walls','plant_or_bridge_intersections','bridge')}
 result['metrics']=metrics
 result['geometry_changed']=sum(not q['geometry_equal']for q in result['changed_objects'].values())
 result['canopy_net_volume_reduction_m3']=sum(q['net_volume_reduction_m3']for q in result['changed_objects'].values()if q['kind']=='canopy')
 result['non_dual_crown_changes']=[k for k,q in result['changed_objects'].items()if q['kind']=='canopy'and not q['geometry_equal']and not q['dual_crop']]
 result['same_ids']=not (result['missing']or result['added'])
 return result
def write_check(root,label,sites,building,overlay):
 from recheck import examine
 out=root/'qa/cross'/label
 table=dict(base=describe(building),overlay=describe(overlay),sites={},errors={})
 for s in sites:
  try:
   z=examine(s,building,overlay)
   dump(out/(s+'.json'),z)
   w={k:z[k]for k in ['effective_context','object_parts','pairs_total','pairs_after_xy_bbox','affected_base','affected_replacements']}
   table['sites'][s]=dict(**w,replacements=len(z['replacements']),hits=len(z['hits']))
  except Exception as err:
   table['errors'][s]=traceback.format_exc();print('NOT CHECKED',s,repr(err))
  dump(out/'progress.json',table)
 table['complete']=not table['errors'] and set(table['sites'])==set(sites)
 table['clear']=table['complete']and all(x['hits']==0 for x in table['sites'].values())
 dump(out/'summary.json',table)
 return table
def placement_from_receipts(folder,sites):
 # Recover the attested layout context for continuity. Do not trust unbound or stale source paths.
 if folder is None:return None
 sources=[]
 for s in sites:
  ref=load(folder/s/'ready.json')
  branches=ref.get('assemblies',{}).get('car_vs_wall',{})
  if not branches:return None
  key=next(iter(branches));row=branches[key]
  path=(P/key).resolve()
  if P/'buildings' not in path.parents or not (path/s/'ready.json').is_file():return None
  if sha(path/s/'ready.json')!=row.get('receipt'):return None
  sources.append(path)
 return sources[0] if sources and len(set(sources))==1 else None
def bootstrap():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('mode',choices=('build','compare','check'))
 p.add_argument('--dest',required=True,help='new absolute destination under objects, or name under objects/runs')
 p.add_argument('--terrain',default='terrain/out')
 p.add_argument('--buildings',default='buildings/release_base/base',help='settled physical context')
 p.add_argument('--placement',default=None,help='optional layout context for generation only; defaults to settled --buildings')
 p.add_argument('--overlay',default=None,help='registered lod22 replacement folder, example buildings/lod22')
 p.add_argument('--objects',default='objects/out',help='existing packets when running compare or check')
 p.add_argument('--compare',default='objects/out',help='baseline object folder for build or compare')
 p.add_argument('--sites',nargs='+',default=SITES)
 p.add_argument('--expect-same',action='store_true',help='require byte-identical NPZ files')
 a=p.parse_args()
 if set(a.sites)-set(SITES)or len(set(a.sites))!=len(a.sites):p.error('unexpected or duplicate site ID')
 if a.mode=='build' and a.objects!='objects/out':p.error('build only writes --dest/out and does not reuse --objects')
 if a.mode=='compare' and a.overlay:p.error('use check or build with --overlay')
 if a.mode=='check' and a.expect_same:p.error('check excludes comparison')
 work=target(a.dest)
 old=source(a.compare,True)if a.mode!='check' else None
 new=work/'out' if a.mode=='build'else source(a.objects,True)
 terrain=source(a.terrain,True)if a.mode=='build'else None
 building=source(a.buildings)if a.mode!='compare'else None
 extra=source(a.overlay)if a.overlay else None
 placement=(source(a.placement)if a.placement else building)if a.mode=='build'else None
 prior=None
 if a.mode=='build' and extra and not a.placement:
  prior=placement_from_receipts(old,a.sites)
  if prior:placement=prior
  print('Dual placement context',describe(placement),'prior_attested',bool(prior),flush=True)
 work.mkdir(parents=True,exist_ok=False);os.environ.pop('SURFACE',None)
 cfg.OUT=new
 if a.mode=='build':
  cfg.TERRAIN=terrain;cfg.lib=work/'library';cfg.CONTEXT=placement;cfg.BRANCHES=[placement];cfg.OVERLAY=extra
  if placement!=building:cfg.BRANCHES.append(building)
 report=dict(mode=a.mode,requested_sites=a.sites,terrain=describe(terrain),buildings=describe(building),
     placement=describe(placement),placement_from_prior=bool(prior),overlay=describe(extra),objects=describe(new),compare=describe(old),work=describe(work),
     complete=False,issues={},errors={},generated=[],inputs={},software={f.name:sha(f)for f in sorted(E.iterdir()) if f.is_file()and f.suffix in {'.py','.so','.sh','.cpp'}},
     require_identical=a.expect_same)
 dump(work/'run.json',report)
 return a,work,old,new,terrain,building,extra,placement,report
def main():
 a,work,old,new,terrain,building,extra,placement,report=bootstrap()
 def checkpoint():dump(work/'run.json',report)
 try:
  import recheck
  if a.mode=='build':
   import build_library,cars,bridge,trees,ready,verify_all,within,summarize
   # Tracked prototypes require the full registered library even in a one-scene run.
   summarize.SITES=list(a.sites)
   build_library.build()
   for s in a.sites:
    try:
     # Verify every context packet against the receipt before using it for layout.
     _,hs=recheck.inventory(placement,s,True);_,hf=recheck.inventory(building,s,True)
     terrain_sha=sha(terrain/s/'Terrain.npz')
     assert terrain_sha==load(terrain/s/'ready.json')['sha256']
     report['inputs'][s]=dict(placement=hs,context=hf,terrain=terrain_sha,
        sample=sha(terrain.parent/'sample'/(s+'.npz')),source_sha=sha(P/'inputs'/s/'raw.json'))
     if extra:
      alt,extra_digest=recheck.inventory(extra,s,True)
      primary,_=recheck.inventory(building,s,True)
      recheck.merge(primary,alt)
      if load(extra/s/'ready.json').get('terrain_sha',terrain_sha)!=terrain_sha:raise ValueError('overlay terrain mismatch')
      report['inputs'][s]['overlay']=extra_digest
     cars.solve(s,new,rescue=True)
     for spec in load(E/'bridges.json'):
      if spec['site']==s:bridge.make(spec,new)
     trees.build(s,new)
     ready.receipt(s,new)
     verify_all.check(s,building,new,work/'qa/actual')
     within.inspect(s)
     d=load(work/'qa/actual'/(s+'.json'))['summary'];o=load(new/s/'ready.json')
     assert hs==sha(placement/s/'ready.json') and hf==d['buildings'] and d['terrain']==terrain_sha
     if extra:assert extra_digest==sha(extra/s/'ready.json')
     issues={k:d[k]for k in ['car_pairs','car_walls','plant_or_bridge_intersections','unattached','trunk_into_crown']if d[k]}
     interc=load(work/'qa/within'/(s+'.json'))['groups']
     if interc:issues['object_contacts']=interc
     if any(o['warnings'].values()):issues['warnings']=o['warnings']
     if issues:report['issues'][s]=issues
     report['generated'].append(s)
    except Exception:
     report['errors'][s]=traceback.format_exc();print(report['errors'][s],flush=True)
    checkpoint()
  if a.mode in ('build','compare'):
   comparison=dict(scope='NPZ byte identity and attribution, not a geometric accept/reject score',sites={},errors={})
   for s in a.sites:
    try:
     d=diff(s,old,new);comparison['sites'][s]=d
     print('COMPARE',s,'added',len(d['added']),'missing',len(d['missing']),'changed',len(d['different']),flush=True)
     if not d['same_ids']:report['issues']['inventory_'+s]=[d['added'],d['missing']]
    except Exception:
     comparison['errors'][s]=traceback.format_exc()
   comparison['identical']=not comparison['errors'] and all(x['byte_match']for x in comparison['sites'].values())
   report['objects_identical']=comparison['identical']
   if a.expect_same and not comparison['identical']:report['issues']['objects_differ']=True
   if comparison['errors']:report['errors']['comparison']=comparison['errors']
   dump(work/'comparison.json',comparison);checkpoint()
  if a.mode in ('build','check'):
   for label,overlay in [('settled',None)]+([('lod22',extra)]if extra else []):
    table=write_check(work,label,a.sites,building,overlay)
    report[label+'_clear']=table['clear']
    if table['errors']:report['errors'][label]=table['errors']
    if not table['clear']:report['issues'][label]='see qa/cross/'+label+'/summary.json'
    checkpoint()
  if a.mode=='build' and not report['errors']:
   summarize.make_summary(comparison)
   if extra:
    import dual
    records={s+'/'+k:v for s in a.sites for k,v in load(work/'qa'/(s+'_dual.json'))['objects'].items()}
    totals=dual.account(records);report['dual_crop']=totals
    dump(work/'qa/dual.json',dict(summary=totals,objects=records))
    q=load(work/'qa/summary.json');q['additional_crown_trims']=totals;dump(work/'qa/summary.json',q)
 except Exception:
  report['errors']['global']=traceback.format_exc();print(report['errors']['global'],flush=True)
 report['complete']=not report['errors']
 report['passed']=report['complete']and not report['issues']
 checkpoint()
 print(work,'complete',report['complete'],'issues',list(report['issues']),'errors',list(report['errors']),flush=True)
 return 0 if report['passed'] else (1 if report['complete']else 2)
if __name__=='__main__':
 try:sys.exit(main())
 except (ValueError,FileExistsError,FileNotFoundError) as e:
  print('Input rejected:',str(e),file=sys.stderr);sys.exit(2)
