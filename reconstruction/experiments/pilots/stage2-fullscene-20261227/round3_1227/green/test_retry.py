from pathlib import Path
import json
G=Path(__file__).resolve().parent
p=G/'retry_closed.json'
assert p.exists(),'no decision after replaying complete closed-template foot/CGAL checks'
r=json.loads(p.read_text());assert len(r)==1
for row in r:
 assert row['views']>=3 and row['angle_deg']>=6 and row['reason']
 if row['reason']=='eligible_display_candidate':
  assert all(x>=2 for x in row['views_per_foot']) and row['max_gap']<.005
  assert row['rt_check']==row['display_check']==dict(valid=True,closed=True,intersect=False)
print('PASS real D5 candidate recheck',r)
