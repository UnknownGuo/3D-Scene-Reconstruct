from pathlib import Path
import json,hashlib,collections
import numpy as np
G=Path(__file__).resolve().parent;D=G/'cold2';R=G.parents[1]/'round2';load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all((G/(n+'.exit')).read_text().strip()=='0' for n in ('pass2','cold2','chain','rebuild','hydrate'))
summary={};scenes={};counts=collections.Counter();old=collections.Counter();recover=collections.Counter();why=collections.Counter();use=collections.Counter();q=[];alltemplates=collections.Counter();proof=collections.Counter();actual=collections.Counter();trial=collections.Counter();d5old=collections.Counter()
for p in sorted(D.glob('*.audit.json')):
 a=load(p);s=a['site'];f=D/(s+'.json');d=load(f);assert sha(f)==sha(G/'pass2'/f.name) and a['apply_sha']==sha(G/'apply.py') and a['input_sha']==sha(R/'assembled_d5'/s/'model.blend') and a['copy_sha']==sha(D/(s+'.blend'))
 assert not a['alerts'] and a['counts']['natural']==len(a['objects'])==d['natural'] and d['total']==d['natural']+d['remaining']
 row={k:d[k] for k in ['total','d5_natural','d5_fallback','added','remaining','natural']};counts.update(row);row.update(min_clearance_m=min(x['clearance_lower_m'] for x in a['objects'].values()),max_scale_ratio=max(x['scale_ratio'] for x in a['objects'].values()),d5_sha=a['input_sha'],tested_copy=a['copy_sha'],unchanged_non_tree=a['non_tree_before_after_sha'],placement_sha=sha(f),alerts=a['alerts'],reasons=d['remaining_reasons']);scenes[s]=row;why.update(d['remaining_reasons']);use.update(d['usage_added']);actual.update(a['counts']);q+=list(a['objects'].values());alltemplates.update(x['prototype'] for x in a['objects'].values())
 for tag,entry in d['decisions'].items():
  primary=entry['d5_reason'].split(' | ')[0];old[primary]+=1;d5old[entry['d5_reason']]+=1
  if entry['status']=='display_candidate':
   recover[primary]+=1;proof['whole_aabb_clear' if not entry['separation'] else 'narrow_certified']+=1
   for pair in entry['separation']:proof[pair.get('method','separating_plane')]+=1
  else:trial.update(['search_cap' if 'bounded_search' in entry['reject_trials'] else 'finite_grid_or_infeasible'])
assert len(scenes)==7 and counts['d5_fallback']==sum(old.values())==723 and counts['total']==2190 and counts['natural']==len(q) and counts['remaining']==sum(why.values())
summary.update(site=scenes,counts=counts,verification=actual,d5_first_reason=old,d5_full_reason=d5old,added_by_first_reason=recover,rejected=why,limits=trial,added_templates=use,all_templates=alltemplates,separation=proof,apply_sha=sha(G/'apply.py'))
for key,items in [('all',q),('added',[r for r in q if r['new']])]:
 clear=np.array([r['clearance_lower_m'] for r in items]);ratio=np.array([r['scale_ratio'] for r in items]);reach=np.array([t['hit_minus_old_tip_m'] for r in items for t in r['stems']]);sizes=np.array([r['extent_ratio'] for r in items]);summary[key+'_checks']=dict(n=len(items),clearance_min_m=float(clear.min()),clearance_median_m=float(np.median(clear)),scale_max=float(ratio.max()),extent_ratio_min=sizes.min(0).tolist(),registered_stems=len(reach),stem_offset_range=[float(reach.min()),float(reach.max())])
summary['pct']={k:round(100*counts[k]/counts['total'],3) for k in ['d5_natural','natural']};summary['pct']['rescued']=round(100*counts['added']/counts['d5_fallback'],3)
(G/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=1));print({k:v for k,v in summary.items() if k not in ('site','d5_full_reason')});print([(k,*list(r.values())[:8]) for k,r in scenes.items()])
