"""Verify checkpoints, fixed cohorts, conditional decisions and denominator invariants."""
from policy import *
from assembly2 import locked,P2
from review import verify
from collections import defaultdict
key=lambda r:(r['site'],r['id'])
def data(d):return [r for p in sorted((O/d).glob('*.json'))for r in load(p)]
def metric(L,col):
    v=[q[col]for q in L if q.get(col)and q[col]['n']]
    z=dict(n=len(v),pixels=sum(a['n']for a in v),miss=sum(a['missing']for a in v))
    for t in ['30','50','80']:
        z['weighted'+t]=100*sum(a['within'+t]for a in v)/z['pixels']
        z['equal'+t]=100*np.mean([a['within'+t]/a['n']for a in v])
    return z
def verify_data():
    summary=dict(phase2=locked(P2))
    base=load(A/'rows.json');p2={key(r):r for r in load(P2/'assessment/rows.json')}
    fixed=load(O/'rules/decisions.json');assert len(base)==len(fixed)==len(p2)==180
    assert [key(q)for q in base]==[key(q)for q in fixed]
    pairs=data('fit');linked={key(r):r for r in pairs if r['mode']=='linked'}
    assert len(pairs)==166 and len(linked)==83 and all(q['status']=='evaluated' for q in pairs)
    cover={key(r):r for r in data('coverage')};assert len(cover)==83 and cover.keys()==linked.keys()
    selection=set();adj={};edits=0
    for s in sorted({a for a,b in linked}):
        verify(s)
        u=O/'scenes'/s;edits+=len(load(u/'native.json')['edits'])
        for k in load(u/'layout.json')['highlight']:selection.add((s,k))
        if (O/'neighbours'/s).exists():
            for k,r in load(O/'neighbours'/s/'audit.json')['records'].items():
                assert not r['failed'];adj[s,k]=r
    summary.update(native_edits=edits,highlights=sorted(selection),neighbours=len(adj),tested_protected=sum(r['protected']for r in adj.values()))
    assert len(selection)==3 and {k for k,r in adj.items() if r['applied']}==selection
    ledger=[];roll=defaultdict(list)
    for r,g in zip(base,fixed):
        s,k=h=key(g);old=p2[h];x=dict(g,shape=r['shape'],group=r['high_group'],method=r['method'],layer11=r['inspect11'],layer13=old['applied'],layer15=h in selection)
        assert not g['potential'] and g['trial']==g['original'] and (r['development01'],r['radio02'])==('prior_01','prior_02')
        if g['protected']:
            assert h not in selection and old['relation']==[k] and not old['splits']
            assert old['unchanged']==(h!=('village_farm','B056')) and old['applied']==(not old['unchanged'])
        cam=load(P2/'assessment'/s/(k+'.json'))['cameras']
        x['pixels']=old['review_n'];assert (old['review_n']==0)==(r['high_group']=='missing')
        for role,z in cam.items():
            b=z['review11'];c=z['review13']
            z['highlight']=b
            if h in linked:
                q=cover[h][role];rec=linked[h]
                assert rec['blocks'] and rec['action']=='retain_reference'
                f=O/'fit'/s/k/'linked';issues,_=labels({a:load(f/(a+'.json'))for a in ['regions','features']},s,k)
                reasons=set(rec['blocks'])-{'regions'}
                if issues:reasons.add(RULE)
                assert ('regions'in rec['blocks'])==bool(issues)
                x.update(linked_policy=compare(reasons,issues),before=rec['before']['p90'],after=rec['after']['p90'],whole0=rec['before_whole'],whole1=rec['after_whole'],regular=rec['regular'],depth=rec['depth'],blocks=rec['blocks'],lost_folds=rec['lost_folds'],restored_folds=rec['restored_folds'],review=cover[h]['review'],primary=cover[h]['primary'])
                assert x['linked_policy']==('reject','reject')
                if q.get('n'):
                    assert q['n']==b['n'] and q['prior']==q['lost']+q['retained'] and q['after']==q['gained']+q['retained']
                    for a in ['30','50','80']:assert q['b'+a]-q['a'+a]==q['fixed'+a]-q['bad'+a]
                    if h in selection:
                        assert b['within30']==q['a30']and b['hits']==q['prior']
                        z['highlight']=load(f/'views.json')['summary'][role]['joint']
            if b:
                if g['protected']:
                    assert b==z['highlight'] and all(c['within'+t]>=b['within'+t] for t in ('30','50','80'))
                assert all(z[m]['n']==b['n']for m in ['frozen','dev01','review13','highlight'])
                if role=='review':x.update(p11=b['pct30'],p13=c['pct30'],p15=z['highlight']['pct30'])
            roll[role].append(z)
        ledger.append(x)
    assert sum(g['protected']for g in ledger)==38 and sum(g['layer13']for g in ledger)==7
    summary['roster']={role:{k:metric(items,k)for k in ['frozen','dev01','review11','review13','highlight']}for role,items in roll.items()}
    assert all(x['n']==178 for x in summary['roster']['review'].values())
    summary['matched']={}
    for role in ('primary','review'):
        v=[q[role] for q in cover.values() if q[role].get('n')]
        t=sum((Counter(q) for q in v),Counter())
        t.update(dict()) # keep all integer counts
        z=dict(t,n_objects=len(v))
        for c in ('a','b'):
            z[c+'30_eq']=100*np.mean([r[c+'30']/r['n']for r in v])
            z[c+'30_px']=100*t[c+'30']/t['n']
        summary['matched'][role]=z
    aa=data('arrange');bb=data('fixtures')
    assert len(aa)==66 and len(bb)==22 and all(q['status']=='measured'for q in aa+bb)
    for mode in ('xy','labels','lines'):
        q=[x for x in aa if x['mode']==mode]
        summary[mode]=dict(cases=len(q),whole=sum(r.get('whole',False) for r in q) if mode!='lines'else None,depth=sum(r['depth']['passed']for r in q),regular=sum(r['regular']for r in q),contacts=sum(bool(r['contacts'])for r in q))
    summary['fixtures']=dict(all_positive=sum(all(a['n'] for a in r['folds']) for r in bb),whole=sum(r['whole'] for r in bb),unstable=sum(not r['consistent']for r in bb))
    for category in ('conflicts','movable_rim'):
        ext=defaultdict(dict)
        for q in data(category):ext[key(q)][q['variant']]=q
        assert len(ext)==10
        for h,q in ext.items():
            assert {'A','C'}<=set(q)
            assert all(z['scene']['all_valid']==q['A']['scene']['all_valid']and z['scene']['lost']+z['scene']['retained']==z['scene']['baseline_hits'] for z in q.values())
        summary[category]=dict(all4=sum(len(q)==4 for q in ext.values()),four_edited=sum(len(q)==4 and q['C']['edited']for q in ext.values()))
    for name in ['original','joined']:
        cases=[r for r in load(O/'radio/summary.json')if r['variant']==name]
        assert len(cases)==3 and all(a['reopened']for a in cases)
        summary[name]={k:sum(a[k] for a in cases)for k in ['objects','free_edges','triangles','disconnected_creases','nonmanifold_edges','duplicate_interfaces','inconsistent_directions']}
    assert summary['original']['triangles']==summary['joined']['triangles']and not summary['joined']['free_edges']
    save(O/'fixed180.json',ledger);table(O/'fixed180.csv',ledger);save(O/'verification.json',summary)
    print(summary)
if __name__=='__main__':verify_data()
