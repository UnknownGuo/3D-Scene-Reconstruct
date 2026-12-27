"""Freeze paired choices before assembling any display layer.
01 and 02 have independent ownership. 11 is an inspection layer only.
All prior rejected modes and failed attempts are recorded, not silently swapped.
"""
from foundation import *
from audit import bundles,part,clip_pairs
from join_policy import Scene,self_count,tri,add_hits
from meshcraft import solid
from assessment import table,depth_test,ROLES,CUTS
from regions import grade_regions
from collections import Counter,defaultdict
import surface_review as sr
W=Path(os.environ['W']);EXP=W/'experiments'
BASE=EXP/'current_check'
def units(folder,label='full'):
    out={}
    with np.load(folder/(label+'.npz'))as a:
        out['wall']=(a['wall_v'],a['wall_f'],np.full(len(a['wall_f']),900,'i'))
        out['roof']=(a['roof_v'],a['roof_f'],a['roof_id'])
    solids=folder/(label+'_units.npz')
    if solids.exists():
        with np.load(solids)as f:
            for i in range(len(f.files)//3):
                k='unit%d'%i
                out[k]=tuple(f[k+'_'+n]for n in ('v','f','id'))
    return out
def test_geometry(folder,U,F,out):
    with np.load(folder/'oof.npz')as raw:
        need(np.array_equal(U,raw['U']) and np.array_equal(F,raw['fold']),'incomparable oof')
        z=raw['pred']
    report={}
    for i in [0,1,2,-1]:
        label='fold%d'%i if i>=0 else 'full'
        chunks=units(folder,label)
        wall=chunks.pop('wall')
        check={k:sr.evaluate(*q)for k,q in chunks.items()}
        quality=solid(wall,chunks['roof'])
        t=np.vstack([tri(q) for q in chunks.values()])
        own=self_count(np.vstack([tri(wall),t]))
        need(not own,'self contact')
        if i>=0:
            pred=roofs_at(t,U[F==i]);need(np.isfinite(pred).all() and np.allclose(pred,z[F==i],atol=1.e-6,rtol=0),'fold score mismatch')
        report[label]=dict(geometry=check,passed=all(a['passed']for a in check.values()),closed=quality['closed'],self_count=own)
    save(out/'surface_review.json',report)
    return z,all(a['passed'] for a in report.values())
def pairs(path):
    return [(q.name,load(q/'result.json'))for q in sorted(path.iterdir())if (q/'result.json').exists()]
def active_strategy(site,k):
    # Selection of a modeling family follows the registered structure or an
    # explicit geometric failure. No camera success ranking across attempts.
    order=['regular','anchored','v2_both','vault','vault2','vault3','wing','wing2','wing3','wing4','wing5','tree','tree_fix','tree_slope']
    available=[EXP/s/site/k for s in order if (EXP/s/site/k/'result.json').is_file()]
    need(available,'missing work item')
    trials={q.parents[1].name:load(q/'result.json')for q in available}
    measured=[q for q in available if trials[q.parents[1].name]['status']=='measured']
    mode=measured[-1]if measured else available[-1]
    return mode,trials
def default_scores(site,k):
    return load(ROOT/'batch'/site/'objects'/k/'display_check.json')['summary']
def prior_scores(site,k,selected,typ,role):
    ss=default_scores(site,k)[role];old=ss.get('frozen');main=ss.get('actual')
    return dict(frozen=old,main=main,old08=ss.get('enabled',main),old10=ss.get('enabled',main) if selected else main,
                previous_fixed=ss.get('enabled',main) if selected and typ!='boundary' else main)
def prepare(site,out):
    d=ROOT/'batch'/site;inv=load(d/'inventory.json')
    db=bundles(d);baseline=Scene(db,0);rows={}
    for k,c in inv.items():
        if c['category']!='building':continue
        root=out/site/k;root.mkdir(exist_ok=True,parents=True)
        path,trials=active_strategy(site,k);s=path.parents[1].name;trial=trials[s]
        prior=load(BASE/site/k/'decision.json')
        sample=d/'objects'/k/'samples.npz';Ufile=np.load(sample);U=Ufile['U'];F=Ufile['fold']
        ref=W/'meta/regions'/site/k;features=W/'meta/features'/site/k
        need(digest(sample)==load(ref/'definition.json')['sample_digest']==load(features/'definition.json')['sample_digest'],'sample digest')
        need(np.array_equal(F,fold(U)),'fold change')
        frames={role:prior_scores(site,k,prior['prior_10'],prior['old_alt'],role)for role in ROLES}
        summary=dict(site=site,id=k,old_candidate=prior['old_alt'],old10=prior['prior_10'],main01_prior=prior['prior_01'],
            high_group=prior['review_group'],n=len(U),registered=c['registered'],shape=trial['kind'],method=s,
            trial_status=trial['status'],prior_reasons=prior['old_reasons'],prior_rejected=prior['rejected'],screen_evidence=prior['screen'],
            attempts={n:dict(status=r['status'],failure=r.get('error',''),reason=r.get('failures'))for n,r in trials.items()},
            prior_p90=prior['oof_p90'],prior_low=prior['low_p90'],development01='prior_01',radio02='prior_02',
            inspect11=False,diagnostic12=False,review_block=[],new_p90=None,old_p90=None,
            fail01=['no_new_geometry'],regular=None,dep=None,feature_evidence=None)
        if trial['status']=='measured':
            z,regular=test_geometry(path,U,F,root)
            grade=grade_regions(U,F,z,ref);marker=grade_regions(U,F,z,features)
            save(root/'regions.json',grade);save(root/'features.json',marker)
            camera=load(path/'views.json')['summary'];dep=depth_test(camera,'new',default_scores(site,k))
            need(dep==trial['depth'],'paired camera decision drift')
            for role in ROLES:frames[role]['proposed']=camera[role].get('new')
            r7=set(grade['failed']+grade['pending'])-{'all','original'}
            f7=set(marker['failed']+marker['pending'])-{'all','original'}
            fail=[v for v in trial['failures'] if not v.startswith('R6_')]
            if not regular:fail.append('R6_geometry')
            if f7 and 'R7_regions'not in fail:fail.append('R7_regions')
            # All variants are assessed against their own untouched registered checks.
            if not c['registered']:need('R2_supplementary'in fail,'missing supplemental gate')
            summary.update(new_p90=trial['score']['p90'],new_median=trial['score']['median'],
                old_p90=trial['coarse_p90'],new_low=grade['detail'].get('low',{}).get('all',{}).get('p90'),
                regular=regular,failed=grade['failed'],weak=grade['pending'],feature_evidence=sorted(f7),fail01=fail,
                dep=dep['passed'],depth_reasons=dep['failed'],screen=trial['screen']['old'],parts=trial.get('boxes',0),
                old_contact=trial['contacts']['before'],new_contact=trial['contacts']['after'],evidence=str(path.relative_to(W)))
            # Candidate inspection is intentionally separated from automatic release.
            # Require an improvement over the original coarse trial, whole-structure
            # fold support, no missing camera population and no new intersections.
            why=summary['review_block']
            if not regular:why.append('irregular surface')
            if not dep['passed']:why.append('six-camera comparisons')
            if set(grade['failed'])&{'all','original'}:why.append('insufficient global fit')
            if trial['score']['p90']>=trial['coarse_p90']:why.append('no P90 gain')
            if trial['contacts']['after']:why.append('scene contacts')
            if not all(q['solid']for q in trial['passes']):why.append('shell')
            if c['clipped'] or c['covered']<=.52:why.append('weak or partial coverage')
            # Never degrade a protected building against its enabled prior review.
            if prior['review_group']=='high':
                for role,g in frames.items():
                    if not g['old10'] or not g['proposed']or any(g['proposed']['within'+str(t)]<g['old10']['within'+str(t)] for t in CUTS):why.append('protected prior 10')
            summary['inspect11']=not why
            summary['diagnostic12']=regular and not trial['contacts']['added'] and bool(not why or prior['prior_10']or prior['old_alt']=='same_boundary'or prior['prior_01'])
            # Structural/registration conflicts cannot be waived because depth improves.
            if not fail:
                need(not why and prior['proxy_only']and prior['old_reasons']==['prior_screen']and c['registered']and not (r7 or f7),'promotion inconsistency')
                summary['development01']='proposed'
        else:
            summary['review_block']=[trial['status']];summary['failure']=trial.get('error')
        rows[k]=(summary,frames)
    # Resolve conflicting replacements together, checking all resulting neighbours.
    changed={k for k,(r,g)in rows.items()if r['inspect11']}
    while changed:
        scene=Scene(db,0)
        for k in sorted(changed):
            chunks=units(W/rows[k][0]['evidence'])
            scene.put(k,np.vstack([tri(q)for q in chunks.values()]))
        conflict={k:scene.contacts(k,scene.bodies[k]) for k in changed}
        bad={k:x for k,x in conflict.items()if x}
        if not bad:break
        for k,hits in bad.items():
            r=rows[k][0];r['inspect11']=False;r['review_block'].append('combined contacts')
            r['combined']=hits;r['development01']='prior_01'
        changed-=set(bad)
    for k,(r,frames) in rows.items():
        for role,s in frames.items():
            s['dev01']=s.get('proposed')if r['development01']=='proposed'else s['main']
            s['review11']=s.get('proposed')if r['inspect11']else s['dev01']
            valid=[q for q in s.values()if q is not None]
            need(len(set(q['n']for q in valid))<=1,'population mismatch')
        save(out/site/k/'decision.json',r);save(out/site/k/'cameras.json',frames)
    return list(rows.values())
def aggregate(rows,modes):
    totals=[]
    for role in ROLES:
        for group in ['all']+sorted({r['site']for r,_ in rows}):
            sets=[(r,z[role])for r,z in rows if group=='all'or r['site']==group]
            for mode in modes:
                for cm in CUTS:
                    key='within'+str(cm)
                    kept=[(z[mode],z['frozen'],z['main']) for r,z in sets if z['frozen'] and z['frozen']['n']]
                    need(all(x and x['n']==f['n']==m['n'] for x,f,m in kept),'missing depth denominator')
                    n=sum(x['n']for x,_,_ in kept)
                    rows0=dict(site=group,mode=mode,role=role,cm=cm,n_all=len(sets),n_valid=len(kept),
                         pixels=n,hits=sum(x[key] for x,_,_ in kept),missed=sum(x['missing'] for x,_,_ in kept),
                         weighted_pct=100*sum(x[key]for x,_,_ in kept)/n if n else None,
                         equal_pct=100*float(np.mean([x[key]/x['n']for x,_,_ in kept]))if kept else None,
                         gained_vs_01=sum(x[key]>m[key] for x,_,m in kept),worse_vs_01=sum(x[key]<m[key] for x,_,m in kept))
                    totals.append(rows0)
    return totals
def entry(out):
    data=[]
    for site in load(ROOT/'result.json')['scenes']:
        (out/site).mkdir(exist_ok=True,parents=True)
        data.extend(prepare(site,out));print(site,len(data),flush=True)
    rows=[r for r,_ in data];protected=[r for r in rows if r['high_group']=='high']
    need(len(data)==180 and len(protected)==38 and sum(r['n']for r in rows)==682175,'fixed inventory')
    compare=aggregate(data,['frozen','main','old08','old10','previous_fixed','dev01','review11'])
    for rec in compare:
        if rec['site']=='all' and rec['role']=='review':
            need(rec['pixels']==54892806 and rec['n_valid']==178,'population drift')
            if rec['cm']==30:print(rec)
    table(out/'building_comparison.csv',rows);table(out/'comparisons.csv',compare)
    table(out/'protected.csv',protected);table(out/'attempts.csv',[dict(site=r['site'],id=r['id'],method=n,**a)for r in rows for n,a in r['attempts'].items()])
    byroof=[]
    for shape in sorted({r['shape']for r in rows}):
        for s in [p for p in aggregate([(r,g)for r,g in data if r['shape']==shape],['main','dev01','review11'])if p['site']=='all']:
            byroof.append(dict(shape=shape,**s))
    table(out/'by_shape.csv',byroof)
    summary=dict(status=Counter(r['trial_status']for r in rows),gates=Counter(key for r in rows for key in r['fail01']),
        changed01=sum(r['development01']=='proposed'for r in rows),changed02=0,inspect11=sum(r['inspect11']for r in rows),
        diagnostic12=sum(r['diagnostic12']for r in rows),protected=Counter('with' if r['old_candidate']else 'without'for r in protected),
        eligibility='development only',independent_acceptance=False)
    print(summary);save(out/'summary.json',summary);save(out/'comparisons.json',compare);save(out/'rows.json',rows)
if __name__=='__main__':entry(Path(sys.argv[1]))
