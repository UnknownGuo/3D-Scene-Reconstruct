"""Retain all rays. Separate nonobserved dry early hits, edge extension and lower-layer support."""
from sources import *
from clearscan import free
from ledger import labels
from sampler import Terrain
from collections import Counter
PHASE=os.environ.get('RAY_AUDIT','clear4g')
assert PHASE in ('clear4g','clear4h')
VERSION={'clear4g':'border4g','clear4h':'final4h'}[PHASE]
PROBES=O/'border4g/qa' if PHASE=='clear4g' else QA/'final_support'
def evaluate(s):
    ledger=QA/'paired'/PHASE/(s+'.npz')
    z=np.load(ledger)
    r=P/'qa'/PHASE/s
    raw=np.load(r/'hits.npz')
    q=load(r/'results.json')
    mesh=O/VERSION/'out'/s/'Terrain.npz'
    assert q['mesh']==sha(mesh)
    sr=load(ledger.with_suffix('.json'))
    assert sr['mesh']==q['mesh']
    prev=np.load(P/'qa/paired04'/(s+'.npz'))
    new=~np.isin(raw['index'],prev['ray_index'])
    with np.load(mesh) as surf:
        assert np.array_equal(surf['mat'][raw['face']],raw['material'])
        assert np.array_equal(surf['evidence'][raw['face']],raw['source'])
        ext=surf['groups'][raw['face']]==13
    a=np.load(PROBES/(s+'_probe.npz'))
    sel=z['selected'];i=a['rows']
    assert str(a['source_hash'])==sha(ledger) and not int(a['original_vote_change'])
    assert np.array_equal(i,np.flatnonzero(sel)) and np.array_equal(raw['index'],z['ray_id'])
    end=z['endpoint'][i]
    dz=z['ground_minus_endpoint'][i];hit=z['hit_minus_endpoint'][i]
    dense=z['dense_layer'][i]
    peer=z['peer'][i];cl=z['flag'][i]
    joint=(peer>=1)&(cl>=4)
    near=abs(dense-end[:,2])<=.35
    strong=a['strong_map'][:,-1]
    score=a['scores']
    assert np.array_equal(a['strong_map'],free(score[:,2:])&a['valid'])
    assert np.array_equal(np.isfinite(dz),a['valid'][:,-1])
    credible=joint&near
    actual=(score[:,1,0]>=3)&(peer>=2)
    narrow=actual&joint&(abs(dense-end[:,2])<=.48)&(dz>.30)&(dz<=3.5)&strong
    p=q['candidates']
    counts=dict(rays=q['total'],early=len(sel),observed=int((z['source']==0).sum()),water=int(((z['source']!=0)&(z['material']==MAT.index('water'))).sum()),estimated_dry=int(((z['source']!=0)&(z['material']!=MAT.index('water'))).sum()),extended=int(ext.sum()),new_id=int(new.sum()),new_id_extension=int((ext&new).sum()),selected=len(i),selected_border=int(ext[i].sum()),selected_new=int(new[i].sum()),peer=int((peer>0).sum()),hit_gt2_peer=int(((peer>0)&(hit>2)).sum()),same_xy_gt2_peer=int(((peer>0)&(dz>2)).sum()),narrow_before_shore_exclusion=int(narrow.sum()))
    for key,mask in [('eligible_dry',joint),('eligible_dry_dense',credible),('dense_peer_any',(peer>0)&near),('selected_any',np.ones(len(i),bool))]:
        for label,height in [('all',np.ones(len(i),bool)),('same_xy_gt025',dz>.25),('same_xy_gt2',dz>2),('ray_gt2',hit>2)]:
            v=mask&height
            name=key+'_'+label
            counts[name]=int(v.sum())
            counts[name+'_strong_above']=int((strong&v).sum())
            counts[name+'_strong_above_actual']=int((strong&actual&v).sum())
    for j,label in enumerate(labels):
        counts['exclusive_'+label]=int((cl==j).sum())
        counts['gt2_'+label+'_strong_above']=int(((cl==j)&(dz>2)&strong).sum())
    for label,summary in p.items():
        for k in ['rays','early','inferred_or_fill','dual_view','repeat_gt2m_vertical']:counts[label+'_'+k]=summary[k]
    assert counts['early']==counts['estimated_dry']+counts['water']+counts['observed']
    assert counts['eligible_dry_dense_same_xy_gt2']==counts['exclusive_nearby_dense_lower_return']
    assert counts['selected']==sum(counts['exclusive_'+q] for q in labels)
    assert counts['rays']==sum(v['rays']for v in p.values())
    assert counts['early']==sum(v['early']for v in p.values())
    return counts
def all_scenes():
    out={s:evaluate(s)for s in os.environ['SITES'].split()}
    out['all']={k:sum(q[k]for q in out.values())for k in next(iter(out.values()))}
    return out
if __name__=='__main__':
    out=all_scenes();dump(QA/('residuals.json' if PHASE=='clear4g' else 'residuals4h.json'),out)
    for s,v in out.items():print(s,*[v[k]for k in ['selected','selected_border','peer','hit_gt2_peer','same_xy_gt2_peer','eligible_dry_dense_all','eligible_dry_dense_same_xy_gt025','eligible_dry_dense_same_xy_gt2','eligible_dry_dense_same_xy_gt025_strong_above','eligible_dry_dense_same_xy_gt2_strong_above','narrow_before_shore_exclusion']])
    print(out['all'])
