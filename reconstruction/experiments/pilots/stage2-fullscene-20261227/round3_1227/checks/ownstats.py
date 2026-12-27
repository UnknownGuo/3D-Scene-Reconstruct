from core import *
from pathlib import Path
from collections import Counter
import json,sys
X=Path(__file__).resolve().parents[1];A=X/'assess8';d=A/sys.argv[1];pairs=[];c=Counter();sec=load(X/'vision/secondary.json')['buildings'];ins={};V=load(X/'private/facades/manifest.json')
for s in sites:
 if not any(q['pairs']and q['site']==s for q in V.values()):continue
 path=d/(s+'_hit.json');z=load(path);assert z['code']==sha(X/'checks/ownray.py') and z['queries']==sha(d/(s+'.json')) and z['shots']==sha(X/'private/facades/manifest.json') and z['model']==sha(X/'joined8'/s/'model.blend');pairs+=z['pairs']
for a in pairs:
 c.update(paired=1,tested=a['tested'],common=a['common'],rejected=int(not a['sufficient']))
for k,v in sec.items():
 if not (v['supported']or V[k]['requery']):continue
 aa=[r for r in pairs if r['k']==k];ok=len(aa)==2 and all(r['sufficient'] for r in aa);ins[k]=dict(votes=v['labels'],first=[r['common'] for r in aa],mask=[r['tested']for r in aa],pass_both=ok,priority=v['for_inspection']);c.update(eligible=int(v['for_inspection']),eligible_occlusion=int(ok and v['for_inspection']),strong=int(v['supported']),strong_occlusion=int(v['supported']and ok))
save(A/'ownership.json',dict(pairs=pairs,totals=dict(c),review=ins,scope='Geometric first hit on one of the registered triangles, including transparent faces, absolute travel mismatch <1cm. Not material truth.'))
