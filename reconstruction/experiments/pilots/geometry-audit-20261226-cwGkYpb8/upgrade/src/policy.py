"""Read-only assessment replay. Changing trial status cannot promote a model."""
from foundation import *
from regions import grade_regions
from assessment import table,depth_test,screen_q
from collections import Counter
import csv
W=Path(os.environ['W'])
O=Path(os.environ['U'])/'results'
A=W/'products/phase1/assessment'
RULE='R7_regions'
def compare(reasons,issues,*,complete=True):
    old=set(reasons)
    if not complete:return 'unknown','unknown'
    current='reject' if old else 'pass'
    if RULE not in old:return current,current
    # Conjunction over all failing zones. No exception for missing support,
    # unsupported significance, inconsistent folds, changed observations or a new miss.
    if old!={RULE} or not issues:return current,current
    for q in issues:
        if q.get('importance')!='secondary' or q.get('status')!='failed' or not q.get('locked'):return current,current
        folds=q.get('folds',[])
        if len(folds)!=3 or not all(z.get('supported') and z.get('coverage') and z.get('vs_frozen_ok') and
            z.get('no_regression') and z.get('within_residual_cap') and (z.get('original_pass') or z.get('improved_beyond_noise')) for z in folds):
            return current,current
    return current,'potential_only'

def unionarea(U,mask,scale=4):
    # 4-connected occupied XY cells. Count any overlapping region/camera once.
    seen=set(map(tuple,np.floor(U[mask,:2]*scale).astype(int)))
    n=len(seen);best=0;components=0
    while seen:
        todo=[seen.pop()];count=0;components+=1
        while todo:
            x,y=todo.pop();count+=1
            for p in [(x+1,y),(x-1,y),(x,y+1),(x,y-1)]:
                if p in seen:seen.remove(p);todo.append(p)
        best=max(best,count)
    return dict(cells=n,patches=components,largest_xy_m2=best/(scale**2))
def labels(scores,s,k):
    out=[];sparse=0
    for ref,grade in scores.items():
        conf=load(W/'meta'/ref/s/k/'definition.json')['regions']
        for name,q in grade['detail'].items():
            if name in ('all','original'):continue
            critical=conf[name]['critical']
            sparse+=int(not critical and q['status']=='sparse')
            if q['status'] not in ('failed','needs_evidence'):continue
            out.append(dict(region=ref+'/'+name,importance='critical' if critical else 'unknown',locked=False,status=q['status'],
                 count=q['all']['n'],miss=q['all']['miss'],fold_p90=[h['p90'] for h in q['folds']]))
    return out,sparse
def assess(r,folder,U,F,z):
    s,k=r['site'],r['id']
    return {ref:grade_regions(U,F,z,W/'meta'/ref/s/k) for ref in ['regions','features']}
def detail(s,k,d):
    old=load(W/'experiments/prior'/s/k/'decision.json')
    reasons=d.get('additional',[]).copy()
    if d.get('components',{}).get('declined'):reasons+=['unconfirmed_panels']
    if d['score']['p90']>=d['coarse_p90']:reasons+=['no_p90_gain']
    errors=d['contacts'];screens=screen_q(d['passes'][:3])
    recent=list(screens['nonheight'])+[x for x in reasons if not x.startswith(('prior','previous','inherited'))]
    if errors['added']:recent+=['new_intersections']
    if errors['self_count']:recent+=['self_intersection']
    past=list(old['old_reasons'])+[x for x in reasons if x not in recent]+list(old['nonheight'])
    return sorted(set(past)),sorted(set(recent))
def replay():
    rows=load(A/'rows.json');out=[];regions=[];adverse=[]
    pairs={(t['site'],t['id']):json.loads(t['groups']) for t in csv.DictReader(open(A/'matched_buildings.csv',encoding='utf-8-sig'))}
    for r in rows:
        s,k=r['site'],r['id'];u=dict(site=s,id=k,status=r['trial_status'],protected=r['high_group']=='high',reference=r['fail01'],
            original='no_candidate',trial='no_candidate',n=r['n'],potential=False)
        out.append(u)
        if r['trial_status']!='measured':continue
        p=W/r['evidence'];d=load(p/'result.json')
        q=ROOT/'batch'/s/'objects'/k
        with np.load(q/'samples.npz') as a:U,F=a['U'],a['fold']
        with np.load(p/'oof.npz') as a:
            need(np.array_equal(a['U'],U) and np.array_equal(a['fold'],F) and np.array_equal(fold(U),F),'sample drift')
            z=a['pred']
        for ref in ('regions','features'):
            need(load(W/'meta'/ref/s/k/'definition.json')['sample_digest']==digest(q/'samples.npz'),'source drift')
        sc=assess(r,p,U,F,z);issues,sparse=labels(sc,s,k)
        for ref,gr in sc.items():need(clean(gr)==load(A/s/k/(ref+'.json')),'grading drift')
        dep=depth_test(load(p/'views.json')['summary'],'new',load(q/'display_check.json')['summary'])
        original=set(d['failures'])-{'R2_errors','R4_depth','R6_geometry',RULE}
        if not r['regular']:original.add('R6_geometry')
        if not dep['passed']:original.add('R4_depth')
        if set(sc['regions']['failed'])&{'all','original'}:original.add('R2_errors')
        if issues:original.add(RULE)
        need(original==set(r['fail01']),(s,k,original,r['fail01']))
        need(all(x['n_train']==int((F!=x['fold']).sum()) and hashlib.sha256(np.ascontiguousarray(U[F!=x['fold']]).view('u1')).hexdigest()==x['train_digest'] for x in d['passes']),'training provenance')
        old,now=compare(original,issues)
        prior,recent=detail(s,k,d)
        u.update(original=old,trial=now,only_region=original=={RULE},also_failed=bool(issues and original-{RULE}),sparse=sparse,
            pending=sum(t['status']=='needs_evidence'for t in issues),actual_failed=sum(t['status']=='failed'for t in issues),
            historical=prior,current=recent,depth_failed=dep['failed'],potential=now=='potential_only',geometry=digest(p/'full.npz'),
            source=digest(q/'samples.npz'),replayed=True)
        regions.extend(dict(site=s,id=k,**v)for v in issues)
        roll=pairs[s,k]
        if roll['before']['whole'] and not roll['after']['whole']:
            alt=r['old_candidate']=='adjacent'
            parent=np.load(q/('adaptive/oof.npz' if alt else 'oof.npz'))
            need(np.array_equal(parent['fold'],F)and np.array_equal(parent['U'],U),'pair registration')
            prev=parent['proposed' if alt else 'z']
            for i in range(3):
                mask=F==i;err=np.abs(z-U[:,2]);e0=np.abs(prev-U[:,2])
                g=sc['regions']['detail'];part={ref+'/'+seg:t['folds'][i] for ref,data in sc.items()for seg,t in data['detail'].items()
                    if seg not in ('all','original') and t['status']=='failed' and t['folds'][i]['p90'] is not None}
                worst=max(part,key=lambda n:part[n]['p90'],default=None)
                added=mask&(err>.30)&(e0<=.30)
                adverse.append(dict(site=s,id=k,method=r['method'],fold=i,all=g['all']['folds'][i],registered=g['original']['folds'][i],
                    previous=stats(e0[mask]),after=stats(err[mask]),new_over30=int(added.sum()),recovered=int((mask&(e0>.3)&(err<=.3)).sum()),
                    worst=worst,worst_fold=part.get(worst),**unionarea(U,added)))
    obs=[x for x in out if x.get('replayed')]
    summary=dict(n=len(rows),unique=len(set((x['site'],x['id'])for x in out)),measured=len(obs),protected=sum(x['protected'] for x in out),
        triggers=sum(RULE in x['reference']for x in obs),only=sum(x['only_region']for x in obs),concurrent=sum(x['also_failed']for x in obs),
        sparse=sum(x['sparse']for x in obs),pending=sum(x['pending']>0 for x in obs),double=sum({RULE,'R5_not_sole_proxy'}<=set(x['reference'])for x in obs),
        region_types=Counter(x['importance'] for x in regions),potential=sum(x['potential'] for x in obs),eligible_for_exception=sum(x['importance']=='secondary'for x in regions),
        dropped=len(adverse)//3,conclusion='no support for estimating exception benefit',writes01=0,writes02=0)
    need((len(rows),summary['unique'],len(obs),summary['protected'],len(adverse))==(180,180,83,38,30),'audit denominator')
    dest=O/'rules';dest.mkdir(exist_ok=True)
    for fn,o in [('decisions',out),('issues',regions),('losses',adverse)]:save(dest/(fn+'.json'),o);table(dest/(fn+'.csv'),o)
    save(dest/'summary.json',summary);print(summary)
if __name__=='__main__':replay()
