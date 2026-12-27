"""Paired audit of the old trials at fixed footprint. Alternate-boundary geometry
is separately inspected and never inherits a fixed-footprint holdout score."""
from foundation import *
from collections import Counter,defaultdict
from regions import grade_regions
import surface_review as sr
from audit import bundles,part
import csv
W=Path(os.environ['W'])
PROXY={'lower bins','holdout fit'}
ROLES=['primary','review']
CUTS=[30,50,80]
def table(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with open(path,'w',encoding='utf-8-sig',newline='')as out:
        w=csv.DictWriter(out,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(clean(v),ensure_ascii=False)if isinstance(v,(list,dict,tuple))else v for k,v in row.items()})
def depth_test(d,option,ref):
    deltas={};errors=[]
    for role in ROLES:
        x=d[role].get(option)
        a,b=[ref[role].get(h) for h in ('frozen','actual')]
        if not x or not x['n'] or not a or not b:
            errors.append(role+'_no_depth');continue
        need(a['n']==b['n']==x['n']==x['hits']+x['missing'],('depth denominator',role,x,a,b))
        for cm in CUTS:
            ix='within'+str(cm);name=role+str(cm)
            for baseline,y in [('frozen',a),('main',b)]:
                delta=int(x[ix])-int(y[ix]);key=name+'_'+baseline
                if delta<0:errors.append(key)
                deltas[key]=100*delta/x['n']
    return dict(passed=not errors,failed=errors,delta_pp=deltas)
def protections(ref):
    a=ref['review'].get('frozen');n=a['n'] if a else 0
    return ('missing' if not n else 'high' if 10*a['within30']>=9*n else 'middle' if 2*a['within30']>=n else 'low')
def mesh_q(db,u):
    v,f=part(db,u)
    return sr.evaluate(v,f,db[1].get(u+'_segment'))
def screen_q(folds):
    rejection=sorted({reason for f in folds if f.get('screen')for reason in f['screen']['reject']})
    registered=len(folds)==3 and all(f.get('screen')for f in folds)
    return dict(registered=registered,old=rejection,nonheight=sorted(set(rejection)-PROXY),
        proxy_only=bool(registered and rejection and not set(rejection)-PROXY),
        proxy_p90=[f['screen']['test_all'][1] if f.get('screen') else None for f in folds])
def diagnosis(c,j,r,g,q,dep,grp):
    tags=[]
    if not c['registered']:tags.append('supplementary')
    if c['clipped']:tags.append('clipped')
    if c['covered']<=.52:tags.append('low_coverage')
    if c['old_status']!='joined':tags.append('joint_gap')
    if j['assembly'] or j['issues']:tags.append('assembly_or_input')
    if not dep['passed']:tags.append('depth_or_missing')
    if 'no_p90_gain'in j['reasons']:tags.append('no_p90_gain')
    if r['nonheight']:tags.extend(['screen_'+s.replace(' ','_')for s in r['nonheight']])
    if not q['passed']:tags.append('irregular')
    if not g['passed']:tags.append('holdout_or_local')
    if grp=='high':tags.append('retain_if_no_proven_gain')
    if grp=='missing':tags.append('review_missing')
    return tags
def audit_scene(site,out):
    d=ROOT/'batch'/site;db=bundles(d)
    join=load(d/'join.json');selected=set(load(d/'review_view.json')['selected'])
    results=[]
    for k,j in join.items():
        if j['kind']!='building':continue
        old=d/'objects'/k;target=out/site/k
        target.mkdir(exist_ok=True,parents=True)
        c=load(old/'case.json')
        ref=load(old/'display_check.json')['summary']
        typ=j['alt'];trial=load(old/'fit_report.json')
        # Score the old *same footprint* roof. Overlays changing the outline
        # are assessed separately for stage two, including the optional modules.
        if typ=='adjacent':
            trial=load(old/'adjacent.json');hold=old/'adaptive/oof.npz'
            mesh=old/'adaptive/geometry.npz';val='proposed'
        else:
            hold=old/'oof.npz';mesh=old/'geometry.npz';val='z'
        a=np.load(old/'samples.npz');o=np.load(hold)
        need(np.array_equal(a['U'],o['U']) and np.array_equal(a['fold'],o['fold']),'grid or split drift')
        zone=W/'meta/regions'/site/k
        need(load(zone/'definition.json')['sample_digest']==digest(old/'samples.npz'),'samples changed')
        grades=grade_regions(a['U'],a['fold'],o[val],zone)
        altmesh=mesh_q(db,k+'.outline.roof')if k+'.outline.roof'in db[0] else None
        if j['main']:check=mesh_q(db,k+'.roof');tested='actual';surface='01'
        elif typ in ('adjacent','same_boundary'):
            need(altmesh is not None,'missing overlay');check=altmesh;tested='enabled';surface='08'
        else:
            m=np.load(mesh);check=sr.evaluate(m['roof_v'],m['roof_f'],m['roof_id']);tested='main';surface='saved_trial'
        views=ref if tested!='main' else load(old/'views.json')['summary']
        dep=depth_test(views,tested,ref);g0=protections(ref)
        sc=screen_q(trial['folds'])
        failures=[];folds=trial['folds']
        if typ=='adjacent':
            need(all((old/'adaptive'/('fold%d.npz'%i)).exists()for i in range(3)),'fold files missing')
            for i in range(3):
                z=np.load(old/'adaptive'/('fold%d.npz'%i));take=a['fold']==i
                if 'roof_v'in z:
                    actual=roofs_at(z['roof_v'][z['roof_f']].astype(float),a['U'][take])
                    need(np.allclose(o[val][take],actual,rtol=0,atol=2e-5),'adaptive folds')
        elif not all(q['score_surface']=='mesh'for q in folds):failures.append('R1_fold_geometry')
        if not c['registered']or not sc['registered']:failures.append('R2_supplementary')
        if {'original','all'} & set(grades['failed']):failures.append('R2_errors')
        other=sorted(set(j['reasons'])-{'prior_screen','validation_error'})
        if other or j['issues'] or j['assembly'] or sc['nonheight']:failures.append('R3_prior_or_assembly')
        if not dep['passed']:failures.append('R4_views')
        if not j['main'] and (not sc['proxy_only'] or typ!='same_boundary' or j['reasons']!=['prior_screen']):failures.append('R5_not_sole_proxy')
        if not check['passed']:failures.append('R6_geometry')
        if set(grades['failed'])-{'all','original'} or grades['pending']:failures.append('R7_regions')
        # The historical layers are immutable. This is a comparison decision only.
        score=grades['detail']['all']
        fields=dict(site=site,id=k,initial_mode=trial.get('method'),old_alt=typ,prior_01=j['main'],prior_10=k in selected,
            registered=c['registered'],review_group=g0,n=int(a['N']),all_n=len(a['U']),surface=surface,
            old_reasons=j['reasons'],old_assembly=j['assembly'],issues=j['issues'],additional=j.get('secondary_reasons',[]),
            screen=sc['old'],nonheight=sc['nonheight'],proxy_only=sc['proxy_only'],oof_p90=score['all']['p90'],
            low_p90=grades['detail'].get('low',{}).get('all',{}).get('p90'),
            proxy_p90=sc['proxy_p90'],fold_p90=[q['p90'] for q in score['folds']],
            regular=check['passed'],failed_segments=check['failed_segments'],alt_regular=altmesh and altmesh['passed'],
            failed_regions=grades['failed'],weak_regions=grades['pending'],depth_ok=dep['passed'],
            rejected=failures,eligible01=not failures,update02=False,
            diagnostics=diagnosis(c,j,sc,grades,check,dep,g0),**dep['delta_pp'])
        save(target/'decision.json',dict(**fields,old_join=j,screen_detail=sc,depth=dep))
        save(target/'mesh.json',check)
        if altmesh:save(target/'overlay.json',altmesh)
        save(target/'regions.json',grades)
        results.append(fields)
    print('checked',site,len(results),flush=True)
    return results
def run(out):
    rows=[]
    for site in load(ROOT/'result.json')['scenes']:rows+=audit_scene(site,out)
    need(len(rows)==180 and sum(r['all_n']for r in rows)==682175,'accounting')
    skip=[r for r in rows if not r['old_alt']];prot=[r for r in rows if r['review_group']=='high']
    cnt=Counter(r['review_group'] for r in skip)
    need(cnt==dict(low=40,middle=43,high=23,missing=2) and len(prot)==38,'denominator drift')
    anchors=[r for r in rows if (r['old_alt']=='same_boundary' and r['old_reasons']==['prior_screen'])or (r['site'],r['id'])==('plymouth','B014')]
    need(len(anchors)==9,'anchor set')
    for grp,rr in [('fixed180',rows),('no_candidate108',skip),('protected38',prot),('anchors9',anchors)]:table(out/(grp+'.csv'),rr)
    other=defaultdict(Counter)
    for r in skip:other[r['review_group']].update(r['diagnostics'])
    stats=dict(counts=cnt,diagnosis=other,gates=Counter(k for r in rows for k in r['rejected']),
        old_candidates=Counter(r['old_alt']or'none' for r in rows),
        overlay_irregular=Counter(r['old_alt']for r in rows if r['alt_regular'] is False),
        accepted=[(r['site'],r['id'])for r in rows if r['eligible01']],sample_count=sum(r['all_n']for r in rows),
        screen_exceptions=[(r['site'],r['id']) for r in rows if r['proxy_only']])
    print(stats);save(out/'stats.json',stats)
if __name__=='__main__':run(Path(sys.argv[1]))
