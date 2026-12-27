from pathlib import Path
import json
for f in ('config/tower.json','runs/tower/case.json'):
    p=Path(f);d=json.loads(p.read_text())
    d['selection']='legacy_ranked'
    d['views_sha']='c3a4b5e84295c6b6fa160123f645d0dc1a2eed0d0b40cfc1a3f6efb21515aa29'
    p.write_text(json.dumps(d,indent=1))
p=Path('src/views.py');s=p.read_text().replace("    seen=set();rows=[]", """    # The pre-tile selector (evidence_tools.select_views) holds ranks 1,4,8,13,20
    # as development feedback. It predates the cover-v1 hash selector. Bind its exact ordered receipt.
    ranked=case.get('selection')=='legacy_ranked'
    if ranked:
        ref=src(case['reference'])
        need(digest(ref/'views.json')==case['views_sha'] and 'union' not in v,'ranked selection changed')
        need(load(ref/'input.json')['source']==token,'ranked source')
        ordered={p['name']:role for role in ('primary','review')for p in v[role]}
        need(len(ordered)==len(v['primary'])+len(v['review']) and set(ordered)<=allow,'ranked membership')
    seen=set();rows=[]""").replace("and get_role(n)==r","and (ordered[n] if ranked else get_role(n))==r")
p.write_text(s)
