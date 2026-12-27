from pathlib import Path
import json
p=Path(__file__).resolve().parent/'seats.json'
assert p.exists(),'missing D5 contact and occupancy re-check'
j=json.loads(p.read_text());assert len(j['accepted'])==2 and len(j['deferred'])==4
assert all(max(abs(x) for x in a['toe_gap_m'])<.005 for a in j['accepted'])
assert sum(r['reason']=='support_step' and r['prior_max_deviation_m']>=.095 for r in j['deferred'])==2
assert all('d5_original_safety' in x for x in j['deferred']), 'D5 retry has not rechecked original depth and occupancy gates'
print('PASS seats',j)
