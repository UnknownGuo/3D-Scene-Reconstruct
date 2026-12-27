"""RED: a new clean, attributable facility must be auto-mounted in isolation."""
from pathlib import Path
import json,hashlib
P=Path(__file__).resolve().parent
s=P/'sandbox/receipt.json'
assert s.is_file(), 'no dedicated sandbox proving fire hydrant cold mount'
d=json.loads(s.read_text());assert d['site']=='sandbox' and d['live_added']==0
assert set(d['mounted'])=={'fire_hydrant','gate','picnic_table','bench'}
for k,r in d['mounted'].items():
    m=json.loads((P/r['metadata']).read_text()); mesh=P/r['mesh']
    assert m['license']=='CC0-1.0' and m['sha256']==hashlib.sha256(mesh.read_bytes()).hexdigest()
    assert m['topology']==dict(valid=True,closed=True,intersect=False)
    assert r['reopened'] and r['source']=='inferred' and abs(r['min_z_m'])<.0008 and r['uniform_scale']==1
assert d['mounted']['fire_hydrant']['id']=='fire_hydrant'
print('PASS cold, licensed sandbox only')
