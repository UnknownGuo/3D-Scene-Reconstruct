import json,runpy,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
if (D/'rollup.py').is_file():
    final=runpy.run_path(str(D/'rollup.py'))['summary']()
else:final={'sites':{}}
assert len(final['sites'])==7,'missing approved cold-open audit'
q=final['all']; assert q['buildings']==258 and q['faces']==250174 and q['envelope_segments']==12568
assert q['islands']==q['islands_after']==24 and q['visual_before']==24 and q['visual_after']==0
assert q['new_panes']==2 and q['extras_before']==84 and q['changed_segments']==7 and q['withheld']==52
assert q['new_panes']+q['withheld']==54
assert q['covered_after']>q['covered_before'] and q['shell_after']>q['shell_before']
(D/'result.json').write_text(json.dumps(final,indent=1,sort_keys=True,allow_nan=False))
print('RELEASE',json.dumps(q,sort_keys=True))
