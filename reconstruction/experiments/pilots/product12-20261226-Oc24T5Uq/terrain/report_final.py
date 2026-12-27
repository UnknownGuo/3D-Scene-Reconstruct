"""Quantitative release sheet. No geometry generation or evidence selection."""
from sources import *
from sampler import Terrain
from clearscan import free
SITES=os.environ['SITES'].split()
def rayset(folder,s,version):
    d=folder/s;q=load(d/'results.json')
    assert q['mesh']==Terrain(s,O/version/'out').version
    hits=np.load(d/'hits.npz');sup=np.load(d/'support_exact.npz')
    idx=hits['index'];assert len(np.unique(idx))==len(idx)
    assert np.array_equal(hits['face'],sup['face']) and np.array_equal(hits['source'],sup['ev']) and np.array_equal(hits['material'],sup['mat'])
    assert np.array_equal(free(sup['score']),sup['strong'])
    chosen=(sup['ev']!=0)&(sup['mat']!=MAT.index('water'))&(sup['strong']|sup['asset'])
    return q,idx,idx[chosen],hits,sup
def compare(s,d0,d1,v0,v1,target):
    q,a,i,h0,b0=rayset(d0,s,v0);r,b,j,h1,b1=rayset(d1,s,v1)
    assert q['total']==r['total']and q['observations']==r['observations']
    plus=np.setdiff1d(b,a);elev=np.setdiff1d(j,i)
    allids=np.intersect1d(a,b)
    assert np.array_equal(h0['endpoint'][np.searchsorted(a,allids)],h1['endpoint'][np.searchsorted(b,allids)])
    assert np.isin(target,a).all()
    detail=[]
    for key in elev:
        x=int(np.searchsorted(a,key));y=int(np.searchsorted(b,key));common=x<len(a)and a[x]==key
        detail.append(dict(id=int(key),new_ray=not common,endpoint=h1['endpoint'][y],first=h0['location'][x]if common else None,second=h1['location'][y],
                           before=b0['score'][x]if common else None,after=b1['score'][y]))
    return dict(total=q['total'],early_before=len(a),early_after=len(b),added_early=plus,removed_early=np.setdiff1d(a,b),strong_before=len(i),strong_after=len(j),removed_strong=np.setdiff1d(i,j),added_strong=detail,targets=len(target),still_early=np.intersect1d(target,b),wheel=r['candidates']['wheel']['early'],wall=r['candidates']['wall_foot']['early'])
def g2_counts():
    fields=['preexisting_observed','estimated','estimated_nonwater','estimated_water']
    out={}
    for s in SITES:
        r,ids,j,h,q=rayset(P/'qa/clear4h',s,'final4h')
        z=np.load(QA/'paired/clear4h'/(s+'.npz'))
        assert np.array_equal(ids,z['ray_id'])
        src=z['source']!=0;water=z['material']==MAT.index('water')
        peer=z['peer']>0;end3=q['target'][:,0]>=3;high=z['ground_minus_endpoint']>2;eligible=(z['flag']>=4)&peer
        low=abs(z['endpoint'][:,2]-z['dense_layer'])<=.35
        top=np.load(O/'final4h/out'/s/'Terrain.npz')['groups'][h['face']]==13
        k={}
        for group,f in zip(fields+['outer'],[~src,src,src&~water,src&water,top]):
            k[group]=dict(total=f.sum(),original_confirmed=(f&h['confirmed']).sum(),peer=(f&peer).sum(),endpoint_surf3=(f&end3).sum(),peer_surf3=(f&peer&end3).sum(),first_strong=(f&q['strong']).sum(),first_peer_end3=(f&q['strong']&peer&end3).sum(),
              same_xy_gt2=(f&high).sum(),same_xy_gt2_peer=(f&high&peer).sum(),dry_domain_peer_low_gt2=(f&high&eligible&low).sum(),dry_domain_peer_low_gt2_end3=(f&high&eligible&low&end3).sum(),
              confirmed_vertical_ft_gt2=(f&h['confirmed']&(h['z_gap']>2)).sum())
        out[s]=k
    out['pooled']={g:{k:int(sum(x[g][k]for x in out.values()))for k in out[SITES[0]][g]}for g in fields+['outer']}
    return out
def main():
    geo=load(QA/'geometry4h.json')
    h=load(QA/'final_height4h/summary.json')
    d=load(QA/'residuals4h.json')
    centres={s:load(QA/'final_support'/(s+'_recheck.json')) for s in SITES}
    for s,v in centres.items():
        assert v['sha_after']==geo['sites'][s]['sha'] and v['sha_before']==Terrain(s).version
        assert load(QA/'height'/(s+'.json'))['protocol']==sha(O/'PROTOCOL.md')
        assert load(QA/'final_height4h'/(s+'.json'))['terrain']==geo['sites'][s]['sha']
    counts={g:{k:int(sum(centres[s]['metrics'][g][k]for s in SITES))for k in centres[SITES[0]]['metrics'][g]}for g in centres[SITES[0]]['metrics']}
    ck={'per_scene':centres,'pooled':counts}
    change={}
    for s in SITES:
        p=O/'final4h/qa'/(s+'_change.json')
        if not p.exists():continue
        ids=load(p)['ids']
        change[s]=compare(s,P/'qa/clear4g',P/'qa/clear4h','border4g','final4h',ids)
        print(s,len(ids),'target uncorrected',len(change[s]['still_early']))
    trial={}
    for s in SITES:
        p=O/'rx4i/qa'/(s+'.json')
        if not p.exists():continue
        data=load(p);targ=[a['ray_id']for a in data['observations']if a['trial']]
        trial[s]=dict(test=data,trace=compare(s,P/'qa/clear4h',O/'rx4i/trace','final4h','rx4i',targ),decision='diagnostic_only_rejected')
    reg=g2_counts();rx=load(QA/'receiver.json')
    assert rx['pooled']['high']['eligible']['rows']==reg['pooled']['estimated_nonwater']['dry_domain_peer_low_gt2']
    assert d['all']['early']==reg['pooled']['preexisting_observed']['total']+reg['pooled']['estimated']['total']
    print('DRY',counts['dry_estimated']);print('estimated dry',reg['pooled']['estimated_nonwater'])
    results=dict(version='final4h',geometry=geo,prioritive_checks=dict(clearance='unresolved',hard_terrain='14 development groups, not external truth',
        independent_truth=False,thresholds_unchanged=True),roster=sha(O/'final4h/qa/manifest.json'),g2_original=d,g2_full=reg,
        centres=ck,receiver=rx,vertical_checks=h,patch4h=change,rejected_trial=trial)
    dump(QA/'terrain_summary.json',results)
if __name__=='__main__':main()
