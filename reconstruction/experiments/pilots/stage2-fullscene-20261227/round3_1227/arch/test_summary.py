import json,runpy,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
if (D/'summarize.py').exists():
    totals=runpy.run_path(str(D/'summarize.py'))['summary']()
else:totals={'sites':{}}
assert len(totals['sites'])==7,'missing cold receipts'
q=totals['all'];assert q['buildings']==258 and q['faces']==250174
assert q['islands']==q['islands_after']==24 and q['visual_before']==24 and q['visual_after']==0
assert q['new_panes']==54 and q['extras_before']==84
assert q['changed_segments']==7 and q['covered_after']>q['covered_before'] and q['shell_after']>q['shell_before']
assert q['envelope_segments']==12568
print('AUDIT',json.dumps(q,sort_keys=True))
(D/'proposal_summary.json').write_text(json.dumps(totals,indent=1,sort_keys=True,allow_nan=False))
