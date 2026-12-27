from pathlib import Path
import json
G=Path(__file__).resolve().parent
assert (G/'release.json').exists(),'missing final closed-mesh release decision'
j=json.loads((G/'release.json').read_text());assert j['real_additions']==[] and j['retry']['status']=='reject_full_footprint'
assert j['retry']['display']['min_gap_m']<-.005 and j['retry']['rt']['min_gap_m']<-.005
assert set(j['legacy'])=={'FX00002','FX00005'}
print('PASS no promotion on hidden deck/ground crossing')
