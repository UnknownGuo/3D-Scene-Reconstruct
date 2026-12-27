from core import *
from pathlib import Path
import sys
X=Path(__file__).resolve().parents[1];D=X/'archlab'/sys.argv[1];D.mkdir(exist_ok=False);z=load(X/'archlab/triage.json');p=X/'private/facades';sec=load(X/'vision/secondary.json');a=load(p/'manifest.json');own=load(X/'assess8/ownership.json');out={};assert sha(p/'manifest.json')==sec['manifest'] and sha(p/'bound.json')==sec['answers'];candidates=sec['buildings']
for k,r in candidates.items():
 if not r['for_inspection']:continue
 meta=a[k];g=own['review'][k];pairs=meta['pairs'];hashes=[sha(p/t['file'])for t in pairs];assert hashes==[t['sha'] for t in pairs];assert len(hashes)==2;assert len(set(n for t in pairs for n in t['names']))==4;label=z['readings'][hashes[0]];cl={'metal_rib':'metal','tile_overlap':'tile'}.get(label);ok=bool(g['pass_both'] and cl and r['labels']==[cl,cl] and r['still_default'] and r['role']=='roof');out[k]=dict(site=r['site'],id=r['id'],material=('roof_metal' if cl=='metal' else 'tile') if ok else 'concrete',faces=sorted(meta['faces']),area=r['area_m2'],group=r['group'],use=ok,grade='inferred',geometry_unchanged=True,tickets=r['tokens'],physical_first=g['first'],tri_sha256=meta['tri'],photos=hashes,reading=label,source=sha(X/'archlab/triage.json'))
assert set(t['photos'][0]for t in out.values())==set(z['readings']);save(D/'votes.json',out);print('ARM',[(k,q['material'],len(q['faces']))for k,q in out.items()]);print(sum(q['area']for q in out.values()if q['use']))
