"""Recompute all denominators across the full cohort. No evaluation-dependent selection."""
from assess4 import *
from physical4 import length
def collapse(rows):
    rows=list(rows);n=sum(int(x['pixels'])for x in rows)
    summary=dict(pixels=n,views=sum(x['views']for x in rows),buildings=sum(x['pixels']>0 for x in rows))
    full=[r for r in rows if r['pixels']]
    if not n:return summary
    near=np.sum([r['near_counts']for r in full],0);err=np.sum([r['sum_abs2']for r in full],0)
    summary.update(near_counts=near,sum_abs2=err,within30=near/n,mae2=err/n,cost=(err+.25*(n-near))/n)
    return summary
def change_class(r):
    if not r['pixels']:return 'unscored'
    a,b=r['mae2'][1],r['mae2'][3]
    return 'improved'if b<a-1.e-8 else'regressed'if b>a+1.e-8 else 'same'
def row_data(label):
    out,seal=read_release(label);identity=digest(out/'locked.json');members=readlist();rows=[]
    for k,r in members.items():
        record=load(locations(label,k)/'assessment.json')
        need(record['key']==k and record['release']==identity and record['methods']==list(METHODS)and not record['formal'],'score drift')
        m,h,models=read_assembly(out,seal,k)
        old=old_assembly(k)
        need(record['count3']==len(old)and record['count4']==len(models),'group discrepancy')
        need(len(record['views'])==record['nviews'] and record['nviews']==sum(v['role']=='review'for v in load(DATA/k/'source.json')['framebook']),'review completeness')
        for j,key in enumerate(BINS):
            value=record['metrics'][key]
            need(value['pixels']==sum(f['pixels'][j]for f in record['views']),'denominator '+k+key)
            if value['pixels']:
                for target in range(4):
                    need(0<=value['near_counts'][target]<=value['pixels'] and -1.e-8<=value['sum_abs2'][target]<=value['pixels']*2+1.e-5,'denominator range')
        for name,sha in record['media'].items():need(digest(asset(k)/name)==sha,'photo changed')
        v3=bool(old);current=bool(models);classification=('retained'if v3 else'new')if current else ('withdrawn'if v3 else'host_only')
        site,bid=check_key(k);counts=m['kinds']
        info=dict(key=k,site=site,bid=bid,tag=r['tag'],area=r['area'],clipped=r['clipped'],status=r['status'],category=classification,
          v3=v3,v4=current,old=len(old),groups=len(models),parts=m['parts'],review=record['nviews'],primary=m['source_plan']['lineage']['primary'],objects=counts,
          modules=sum(o['evidence']['modules']for o in models if o['kind']=='pv_array'),lowered=bool(m['deck']),
          contacts=m['support']['n'],foot_error=m['support']['max_gap'],min_clearance=m['support']['min_clearance'],quality=m['quality'],
          holes=sum(len(h['keys'])for h in m['cuts']),cut_area=sum(h['area']for h in m['cuts']),
          trim_candidates=m['stats'].get('attempted_reveals',0),alternatives=len(m['rejected']),inactive=sum(not o['active']for o in m['objects']),
          limited=sum(o['state']=='limited_depth'for o in models),refitted=sum(bool(o['evidence'].get('aperture',{}).get('geometry_retry'))for o in models),
          revised_rotors=sum(bool(o['evidence'].get('rotor_fit',{}).get('adopt'))for o in models),
          fans=sum(p['name']=='fan_ring'for o in models for p in o['parts']),opening_types=Counter(o['kind']for o in models if o['choice']['selected']=='trimmed_wall'),
          measured=record['metrics'],effect=change_class(record['metrics']['union']),old_objects=record['old_kinds'],observation=record['picked'],
          observability=sum(a['measure']['pixels']>0 for a in record['per_object']),court=m.get('court'))
        rows.append(info)
    return rows
def overall(rows):
    d=dict(n=len(rows),coverage=sum(x['v4']for x in rows),original=sum(x['v3']for x in rows),category=Counter(x['category']for x in rows),
        effects=Counter(x['effect']for x in rows),objects=Counter(),old_objects=Counter(),quality=Counter(),opening_types=Counter(),no_review=[x['key']for x in rows if not x['review']])
    for field in ('old','groups','parts','review','primary','modules','holes','cut_area','contacts','limited','refitted','revised_rotors','lowered','alternatives','inactive','observability','fans','trim_candidates'):
        d[field]=sum(x[field]for x in rows)
    for x in rows:
        for name in ['objects','old_objects','quality','opening_types']:d[name].update(x[name])
    d['host_gaps']=max((x['foot_error']for x in rows if x['foot_error'] is not None),default=None)
    d['min_clearance']=min((x['min_clearance']for x in rows if x['min_clearance'] is not None),default=None)
    d['limited_buildings']=sum(bool(x['limited'])for x in rows)
    d['complete_sites']=sorted({x['site']for x in rows})
    d['metrics']={key:collapse(x['measured'][key]for x in rows)for key in BINS}
    cuts=[x['measured']['union']for x in rows if x['measured']['union']['pixels']]
    if cuts:
        sample=np.array([x['mae2']for x in cuts]);ns=np.array([x['pixels']for x in cuts])
        d['macro_mae2']=np.mean(sample,0);d['median_mae2']=np.median(sample,0);d['macro_near']=np.mean([x['within30']for x in cuts],0)
        d['worst']=[x['key']for x in sorted(rows,key=lambda t:t['measured']['union']['mae2'][1]-t['measured']['union']['mae2'][3]if t['effect']=='regressed'else np.inf)if x['effect']=='regressed'][:6]
        d['largest_signals']=sorted([(x['key'],x['measured']['union']['pixels']/int(ns.sum()))for x in rows],key=lambda t:-t[1])[:5]
        d['median_delta']=np.median(sample[:,3]-sample[:,1]);d['small_samples']=sum(ns<100)
    return d
def summary(label):
    out,seal=read_release(label)
    rows=row_data(label)
    all0=overall(rows);sites={s:overall([x for x in rows if x['site']==s])for s in sorted({x['site']for x in rows})}
    batches={tag:overall([x for x in rows if x['tag']==tag])for tag in sorted({x['tag']for x in rows})}
    classes=defaultdict(list)
    for k in seal['keys']:
        scores=load(locations(label,k)/'assessment.json')
        for a in scores['per_object']:classes[a['kind']].append(a['measure'])
    class_stats={}
    for k,values in classes.items():
        d=collapse(values);d['scored_objects']=d.pop('buildings');d['objects']=len(values);class_stats[k]=d
    need(sum(d['pixels']for d in class_stats.values())==all0['metrics']['visible_now']['pixels'],'object partition')
    need(all0['groups']==sum(seal['kinds'].values())and all0['n']==seal['denominator'],'frozen denominator')
    data=dict(release=digest(out/'locked.json'),summary=all0,sites=sites,batches=batches,classes=class_stats,rows=rows)
    write(D/'review'/label/'summary.json',data)
    print('COVERAGE',all0['n'],all0['original'],all0['coverage'],all0['category'])
    print('COUNT',all0['objects'],'parts',all0['parts'],'cuts',all0['holes'],'PV',all0['modules'],'contacts',all0['contacts'])
    print('REVIEW',all0['review'],all0['no_review'],all0['effects'],'worst',all0.get('worst'))
    for qu in ('union','visible_now','whole','wall','mounted'):
        x=all0['metrics'][qu]
        if x['pixels']:print(qu,x['buildings'],x['pixels'],np.round(x['mae2'],5),np.round(x['within30'],5))
    for name,info in sites.items():print(name,info['n'],info['original'],info['coverage'],info['effects'])
    return data
if __name__=='__main__':summary(sys.argv[1])
