"""Recompute provenance checks from saved external camera scores. No imagery read."""
from seal import *
from preregister import check_code
from itertools import combinations
from policy import O
def summary(key):
    cfg,cat,root=settings(key);s=cfg['key'];target=W/'products/phase3'/s/'detail'/s
    rec=verify_result(root)
    ids={a:{x['sha256']for x in cat['rows'] if x['role']==a} for a in ('model','check','reserve')}
    fl={a:{x['flight_group']for x in cat['rows'] if x['role']==a}for a in ids}
    for a,b in combinations(ids,2):
        assert ids[a].isdisjoint(ids[b]) and fl[a].isdisjoint(fl[b])
    assert all(len(h)==rec['input'][k] for k,h in ids.items())
    src=load(root/'source.json');assert {x['sha256']for x in src['files']}==ids['model']
    doc=load(root/'evaluation/result.json')
    assert doc['changes_after_check']==doc['used_reserve']==0
    assert len(doc['records'])==len(ids['check'])==doc['input']
    assert doc['catalog']==cfg['catalog_sha256']and doc['localized']==sum(r['status']=='located' for r in doc['records'])
    assert all(x['name'].startswith('H') for x in doc['records'])
    stats=Counter()
    for row in doc['records']:
        if row['status']!='located':continue
        for mode,t in row['scores'].items():
            for kind in ['all','modified']:
                for m in ['n','near3']:stats[f'{mode}_{kind}_{m}']+=t[kind][m]
            for v in ['building_pixels','modified_pixels']:stats[mode+'_'+v]+=t[v]
    assert dict(stats)==doc['counts']
    native=load(target/'native.json');roster=load(target/'ledger.json')
    assert native['radio_buffers_unchanged'] and native['restored'] and not rec['independent_acceptance']
    assert native['model_sha256']==digest(target/'development.blend')
    assert len(roster)==rec['ledger_size'] and len(native['edits'])==rec['local_edits']
    assert {r['id']for r in roster if r['action']!='retain'}==set(rec['preview'])
    assert not any(q['status']!='measured'and q['action']!='retain'for q in roster)
    failures=[dict(id=q['id'],reason=q.get('reason',''))for q in roster if q['status']=='failed']
    info=dict({k:v for k,v in rec.items() if k!='release'},hash_count=len(rec['release']),native=native['model_sha256'],radio=native['radio_objects'],
       exposures={k:len(v)for k,v in fl.items()},image_size=sorted(set((x['w'],x['h'])for x in src['files'])),
       check=doc,align=load(root/'alignment.json')['residuals'],categories=Counter(r['category']for r in roster),failures=failures,
       whole=sum(bool(r.get('whole')) for r in roster if r['status']=='measured'),layers=list(load(target/'layout.json')['added_layers']),
       audit_sha256=digest(root/'evaluation/result.json'),geo_sha256=digest(root/'frozen_result.json'))
    print(key,info['ledger_size'],info['status'],info['categories'],info['attempts'],info['preview'],info['local_edits'],info['radio'],doc['localized'],doc['input'],dict(stats))
    return info
def run():
    q={k:summary(k) for k in ['known','public']}
    assert q['public']['lock']==check_code('public')=='d8ff169c8a77c2e4cabb0ec13f35d172b698ad3cb9c0ef4883829943d6d75470'
    assert load(O/'archive.json')['verified']==238
    assert len(load(W/'meta/stage3/public.lock.json')['files'])==459
    save(W/'products/phase3/verified.json',q)
if __name__=='__main__':
    if len(sys.argv)>1:summary(sys.argv[1])
    else:run()
