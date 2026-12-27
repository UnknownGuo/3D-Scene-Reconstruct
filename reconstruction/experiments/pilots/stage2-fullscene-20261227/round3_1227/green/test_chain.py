from pathlib import Path
import json
p=Path(__file__).resolve().parent/'detection.json'
assert p.exists(), 'no binding between five mask batches, gate/table/bench votes and real D5 occupancy'
d=json.loads(p.read_text());assert d['totals']['frames']==1293 and len(d['sites'])==7
for k,n in zip(['gate','bench','picnic_table'],[114,1080,1563]):
 assert d['totals'][k]['masks']==n
 assert sum(x[k]['masks'] for x in d['sites'].values())==n
 assert all(x[k]['masks']==sum(x[k]['filter'].values()) for x in d['sites'].values())
 assert all(x[k]['votes']==x[k]['used']+sum(x[k]['vote_rejects'].values()) for x in d['sites'].values())
 assert all(x[k]['fits']==x[k]['installed']+sum(x[k]['fit_rejects'].values()) for x in d['sites'].values())
assert d['totals']['gate']['votes']==0 and d['totals']['picnic_table']['fits']==1
x=d['conflicts'][0];assert x['center_separation_m']<.1 and len(x['shared_mask_IoU'])>=3
assert d['totals']['bench']['installed']==2
print('PASS',d['totals'],d['conflicts'])
