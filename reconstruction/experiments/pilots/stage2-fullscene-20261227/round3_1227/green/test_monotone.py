from pathlib import Path
import json
p=Path(__file__).resolve().parent/'retry_monotone.json'
r=json.loads((p if p.exists() else p.with_name('retry_closed.json')).read_text())[0]
assert r['display_check']==r['rt_check']==dict(valid=True,closed=True,intersect=False), 'toe correction folded the real template'
assert r['reason']=='eligible_display_candidate' and r['max_gap']<.005 and r['min_all_vertices_gap']>-.005
print('PASS monotone leg correction',r['views'],r['max_gap'],r['min_all_vertices_gap'])
