from core import *
from collections import Counter
from pathlib import Path
import sys
X=Path(__file__).resolve().parents[1];mode=sys.argv[1];R=X/mode;final={};agg=Counter()
for site in sites:
 base=Path('ground_d/out',site,'rays');p=load(base/'results.json');q=load(R/site/'results.json');assert p['total']==q['total'] and p['observations']==q['observations'] and p['script']==q['script'];new=np.load(R/site/'hits.npz');old=np.load(base/'hits.npz');tally={};
 for j,(x,label) in enumerate([(old,'before'),(new,'after')]):
  report=[p,q][j]['candidates']['background'];b=x['type']==0;k=b&(x['source']!=0)&x['confirmed'];assert int(k.sum())==report['dual_view'] and len(np.unique(x['index']))==len(x['index']);idset=lambda a:set(x['index'][a].tolist());tally[label]=(idset(b),idset(b&x['confirmed']),idset(k),idset(k&(x['z_gap']>2)))
 a,u,d,h=tally['before'];b,v,g,e=tally['after'];r=dict(rays=q['candidates']['background']['rays'],early_before=len(a),early_after=len(b),new_early=len(b-a),cleared=len(a-b),dual_before=len(d),dual_after=len(g),new_dual=len(g-d),dual_cleared=len(d-g),new_early_in_dual=len(g-a),recluster=len((g-d)&(a-u)),relabel_or_rehit=len((g-d)&u),two_before=len(h),two_after=len(e),two_added=len(e-h),two_removed=len(h-e),geometric_dual_before=len(u),geometric_dual_after=len(v));assert r['new_dual']==r['new_early_in_dual']+r['recluster']+r['relabel_or_rehit'];agg.update(r);final[site]=dict(stats=r,d5=sha(base/'results.json'),test=sha(R/site/'results.json'),indices=sha(R/site/'hits.npz'))
 np.savez_compressed(R/site/'changes.npz',**{k:np.array(sorted(z),'i8')for k,z in [('new',b-a),('lost',a-b),('new_dual',g-d),('lost_dual',d-g),('new_high',e-h),('lost_high',h-e)]})
print(dict(agg));save(R/'changes.json',dict(sites=final,total=dict(agg)))
