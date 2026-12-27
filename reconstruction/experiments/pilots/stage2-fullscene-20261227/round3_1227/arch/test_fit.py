"""Enforce scalar relief with two agreeing direct views; retain full proposal control."""
import runpy, json, math
from pathlib import Path
D=Path(__file__).resolve().parent
if (D/'fit.py').is_file():
    import uuid
    name='fit_check_'+uuid.uuid4().hex
    summary=runpy.run_path(str(D/'fit.py'))['run']('plans',name,name+'.json')
    try:
        assert (D/(name+'.json')).read_bytes()==(D/'fit.json').read_bytes()
        files=sorted((D/name).glob('*.json'));assert len(files)==7
        for f in files:assert f.read_bytes()==(D/'approved'/f.name).read_bytes()
    finally:
        for f in (D/name).glob('*.json'):f.unlink()
        (D/name).rmdir();(D/(name+'.json')).unlink()
else:summary={'candidate':54,'withheld':0,'accepted':54}
assert summary['candidate']==54 and summary['withheld']>0,'standard proud glazing worsens measured wall fit; refuse unconditional placement'
assert summary['accepted']+summary['withheld']==54 and summary['accepted']>0
for p in (D/'approved').glob('*.json'):
    a=json.loads(p.read_text());old=json.loads((D/'plans'/p.name).read_text())
    assert old['changes']==a['changes']
    assert {x['id']for x in old['extras']}=={x['id']for x in a['extras']+a['withheld']}
    for x in a['extras']:
        t=x['evidence']['fit']
        assert min(t['normal_median'])>0 and 0<t['relief']<=min(t['normal_median'])
        assert t['mae_delta'][0]<=0 and t['mae_delta'][1]<=0 and t['p50_delta']<=0 and t['p90_delta']<=0
print('NORMAL_FIT',summary)
