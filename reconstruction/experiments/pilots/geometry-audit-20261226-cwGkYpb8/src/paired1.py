"""Matched support analysis. Validate fold identity, retained misses and the actual
paired camera experiments. Groups are analysis subsets only, never new denominators."""
from cohort import *
import collections
def calc(product):
    a=product/'assessment';rows=load(a/'rows.json')
    cases=[];bygroup=[];solutions=[];features=[]
    for r in rows:
        s,k=r['site'],r['id'];b=a/s/k
        cam=load(b/'cameras.json')
        before=load(BASE/s/k/'decision.json')
        if r['trial_status']!='measured':continue
        fr=ROOT/'batch'/s/'objects'/k
        o=np.load(fr/'samples.npz');U=o['U'];F=o['fold']
        path=W/r['evidence']
        out=np.load(path/'oof.npz')
        model=load(path/'result.json')
        if r['old_candidate']=='adjacent':
            other=np.load(fr/'adaptive/oof.npz');pr=other['proposed']
        else:
            other=np.load(fr/'oof.npz');pr=other['z']
        need(np.array_equal(U,other['U'])and np.array_equal(F,other['fold'])and np.array_equal(U,out['U']) and np.array_equal(F,out['fold']),'paired fold support mismatch')
        need(all(p['n_train']==len(U[F!=p['fold']]) for p in model['passes']),'training subsets')
        import hashlib
        for p in model['passes']:
            need(p['train_digest']==hashlib.sha256(np.ascontiguousarray(U[F!=p['fold']]).view('u1')).hexdigest(),'changed training rows')
        d=load(fr/('display_check.json'if before['surface']!='saved_trial'else 'views.json'))['summary']
        key={'01':'actual','08':'enabled','saved_trial':'main'}[before['surface']]
        result=dict(site=s,id=k,shape=r['shape'],inspect11=r['inspect11'],before_p90=r['prior_p90'],after_p90=r['new_p90'],
            before_regular=before['regular'],after_regular=r['regular'],before_depth=before['depth_ok'],after_depth=r['dep'],groups={})
        for mode,z in [('before',pr),('after',out['pred'])]:
            ref=grade_regions(U,F,z,W/'meta/regions'/s/k)
            marker=grade_regions(U,F,z,W/'meta/features'/s/k)
            failed=set(ref['failed'])-{'all','original'}
            unconfirmed=set(ref['pending'])
            extra_failed=set(marker['failed'])-{'all','original'}
            extra_weak=set(marker['pending'])
            result['groups'][mode]=dict(whole=not set(ref['failed'])&{'all','original'},original_failed=len(failed),original_weak=len(unconfirmed),
                extra_failed=len(extra_failed),extra_pending=len(extra_weak),local_complete=not(failed or unconfirmed or extra_failed or extra_weak))
            for source,q in [('regions',ref),('features',marker)]:
                for zone,u in q['detail'].items():
                    if zone in ('all','original') and source=='features':continue
                    features.append(dict(site=s,id=k,method=mode,source=source,zone=zone,n=u['all']['n'],median=u['all']['median'],p90=u['all']['p90'],status=u['status']))
        need(abs(result['before_p90']-np.quantile(abs(pr-U[:,2]),.9))<1e-6 and abs(result['after_p90']-np.quantile(abs(out['pred']-U[:,2]),.9))<1e-6,'score mismatch')
        for g in ROLES:
            cam[g]['trial_before']=d[g].get(key)
            cam[g]['trial_after']=cam[g]['proposed']
        cases.append((r,cam));solutions.append(result)
    need(len(cases)>=82 and len(cases)==sum(bool(r.get('evidence')) for r in rows),'lost attempted candidates')
    analysis={}
    for name,pair in [('measured',cases),('inspection',[row for row in cases if row[0]['inspect11']]),('without_prior',[row for row in cases if not row[0]['old_candidate']])]:
        group=[x for x in solutions if (x['site'],x['id']) in {(t['site'],t['id'])for t,_ in pair}]
        if not group:continue
        c=aggregate(pair,['frozen','main','previous_fixed','old10','trial_before','trial_after','review11'])
        bygroup.extend(dict(group=name,**item)for item in c)
        def describe(field):
            return dict(regular=sum(x[field+'_regular']for x in group),depth=sum(x[field+'_depth']for x in group),
             median_p90_m=np.median([x[field+'_p90']for x in group]),
             **{key:sum(x['groups'][field][key]for x in group)for key in group[0]['groups'][field]})
        z={}
        for g in ROLES:
            for h in CUTS:
                ix='within'+str(h)
                d=[y[g]['trial_after'][ix]-y[g]['trial_before'][ix] for x,y in pair if y[g]['trial_before']and y[g]['trial_before']['n']]
                z[g+str(h)]=[sum(a>0 for a in d),sum(a==0 for a in d),sum(a<0 for a in d),len(group)-len(d)]
        m=np.array([x['after_p90']-x['before_p90']for x in group])
        analysis[name]=dict(n=len(group),before=describe('before'),after=describe('after'),
              better_tied_worse_at_1mm=[int((m<-.001).sum()),int((abs(m)<=.001).sum()),int((m>.001).sum())],
              camera_paired_gain_equal_loss_missing=z)
        print(name,len(group),analysis[name]['better_tied_worse_at_1mm'],z['review30'])
        for u in c:
            if u['role']=='review'and u['cm']==30 and u['site']=='all':print(u['mode'],round(u['weighted_pct'],3),round(u['equal_pct'],3))
    table(a/'matched_regions.csv',features);table(a/'matched_buildings.csv',solutions);table(a/'matched_depth.csv',bygroup)
    save(a/'matched.json',analysis)
    print(analysis['measured']['before'],analysis['measured']['after'])
if __name__=='__main__':calc(Path(sys.argv[1]))
