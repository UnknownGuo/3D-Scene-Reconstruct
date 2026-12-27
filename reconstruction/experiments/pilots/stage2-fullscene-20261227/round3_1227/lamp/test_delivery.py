"""End-to-end data merger acceptance (run after the reopen & independent audit)."""
import json,csv,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
assert (p/'summary.json').exists(),'missing validated summary'
m=json.loads((p/'summary.json').read_text())
assert len(m['sites'])==7 and m['lamps']==205 and m['poles']==46
assert m['changed']+sum(m['unresolved'].values())==205
assert m['changed']==m['checks']['valid']==m['checks']['independent_n']
assert m['apply_sha256']==hashlib.sha256((p/'apply.py').read_bytes()).hexdigest()
with (p/'ledger.csv').open() as f:rows=list(csv.DictReader(f))
assert len(rows)==251 and len({(r['site'],r['id']) for r in rows})==251
assert all(r['changed']=='False' for r in rows if r['kind']=='pole')
assert sum(r['changed']=='True' for r in rows)==m['changed']
print('summary, manifest, ledger PASS',len(rows))
