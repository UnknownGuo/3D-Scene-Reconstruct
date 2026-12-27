from evidence import *
from html import escape
import re
WHY={'testable':'边界试算已完成','not_applicable':'未作边界改动','insufficient_stability':'屋形不稳，保留原轮廓','outline_guard':'轮廓条件不满足','disputed_partition':'新旧边界差异或相邻分区不合适','inconsistent_extent':'改动范围缺少多视支撑','geometry_guard':'轮廓建面未通过','out_of_range':'超出单轮廓适用范围','insufficient_support':'边缘支撑不足'}
def words(x):return '、'.join(REASON.get(q,q)for q in x.split('|') if q)
def f0(v):return None if v==''or v is None else float(v)
def choose(v,k):
    if v.get(k) is None or v.get(k)=='':return None
    return v[k]=='True'
def gnum(a,b):return 100*float(a)/float(b)if a and b and int(b) else None
def enumerate_results():
    r=load(ROOT/'result.json');need(r['verified']and not r['independent_acceptance']and not r['promoted'],'review status')
    out=[];table=[];outreg=[];seams=[]
    with open(ROOT/'buildings.csv',encoding='utf-8-sig',newline='')as f:rows=list(csv.DictReader(f))
    need(len(rows)==r['objects']and len({(i['site'],i['id'])for i in rows})==len(rows),'inventory divergence')
    for name,scene in r['scenes'].items():
        a=ROOT/'batch'/name
        def read(k):return load(a/(k+'.json'))
        book=read('display_book');need(scene['sha256']==book['binding']==digest(a/'model.blend'),'stale comparison')
        j=read('join');inventory=read('inventory');views=read('review');ad=read('adaptive');trial=read('transfer')
        need(not scene['display_regressions']and scene['rt']['loaded_mesh_buffers_exact'],'candidate display or export')
        filtered=[q for q in rows if q['site']==name and q['role']=='building']
        for q in rows:
            if q['site']!=name:continue
            k=q['id'];c=inventory[k];offer=q['candidate'];main=choose(q,'main_installed')
            status='main' if main else ('option' if offer else ('kept'if q['role']=='building' else q['role']))
            obj=j[k];im=book['entries'].get(k,{})
            reason=words(q['reasons']);guard=words(q['secondary_reasons']);reject=words(q['assembly']);sec=ad.get(k,{})
            edge=views[k].get('boundary',{}).get('status','')
            fig=im.get('figure') or []
            need(bool(offer)==('enabled'in fig)and bool(main)==('actual'in fig),'gallery stale '+name+'/'+k)
            for tag in fig:
                need((AS/'cases'/(name+'-'+k+'-'+tag+'.jpg')).is_file(),'missing view')
            def measures(role):
                return dict(n=int(q[role+'_old_rays'] or '0'),**{key:[gnum(q[role+'_'+key+'_'+h],q[role+'_old_rays']) for h in ['30','50','80']]for key in ('old','main','on')})
            def score(h):
                x=trial[k].get(h,{})
                return [x.get('median'),x.get('p90'),x.get('p95')]
            raw=views[k].get('depth',{}).get('review',{});ct=sec.get('depth',{}).get('review',{})
            oldmain=raw.get('main',{}).get('pct30') if raw.get('main',{}).get('n') else None
            oldalt=ct.get('proposed',{}).get('pct30') if ct.get('proposed',{}).get('n') else None
            if sec.get('partition',{}).get('used'):
                pair=sec['partition'];outreg.append(dict(id=k,site=name,n=sec['n'],**pair))
            if obj.get('precision_repair'):
                seams.append(dict(id=k,site=name,shift=obj['seam_max_m']*1000,area=obj['seam_changed_m2']))
            out.append(dict(site=name,code=k,name=SITE[name],pilot=q['pilot'],kind=q['role'],status=status,main=main,option=ALT.get(offer,''),offer=offer,
                method=METHOD.get(q['method'],'—'),retry=METHOD.get(q['secondary'],''),explicit=choose(q,'registered'),bins=int(q['bins']),upper=int(q['upper']),
                coverage=c.get('covered'),a=c.get('area'),z=c.get('z0'),screen=choose(q,'initial_legacy_check'),old=score('old'),fit=score('main'),recovery=f0(q['secondary_p90_m']),
                folds=[s['main']['p90'] for s in trial[k].get('folds',[])],latefolds=[s['main']['p90']for s in sec.get('folds',[])],candidateDepth=oldalt,initialDepth=oldmain,
                alerts=reason,guard=guard,reject=reject,edge=WHY.get(edge,edge),clipped=c.get('clipped',False),repartitioned=bool(obj.get('repartitioned')),seam=obj.get('seam_max_m'),local=sec.get('partition'),
                notes=sec.get('guard',''),frame=im.get('frame'),role=im.get('role'),fig=fig,primary=measures('primary'),review=measures('review')))
        def nsum(k):return sum(int(v[k] or 0)for v in filtered)
        n=nsum('review_old_rays');ns=scene['tested'];opts=len(scene['options'])
        table.append(dict(site=name,name=SITE[name],n=ns,extra=scene['inventory']-ns,display=sum(bool(v['review_old_rays'])for v in filtered),fit=sum(float(v['oof_p90_m'])<float(v['old_p90_m'])for v in filtered),regs=sum(v['registered']=='True'for v in filtered),retry=sum(bool(v['secondary'])for v in filtered),n01=len(scene['main']),n08=opts,kept=ns-len(set(scene['main'])|set(scene['options'])),counts=n,depth=[100*nsum('review_'+q+'_30')/n if n else None for q in ('old','main','on')],rt=scene['rt']))
    items=[a for a in out if a['kind']=='building']
    need(len(items)==r['buildings'] and sum(z['review']['n'] for z in items)==r['display']['all']['rays'],'pixel count')
    r['sites']=table;r['regular']=outreg;r['seams']=seams
    r['unweighted']={}
    for role in ['primary','review']:
        a=[i[role]for i in items if i[role]['n']]
        r['unweighted'][role]={'n':len(a),'rates':{k:np.mean([i[k]for i in a],axis=0).tolist()for k in ('old','main','on')},
         'drop':{k:np.sum([np.array(i[k])<i['old']for i in a],axis=0).tolist()for k in ('main','on')},'gain':{k:np.sum([np.array(i[k])>i['old']for i in a],axis=0).tolist()for k in ('main','on')}}
    r['cases_by_method']=dict(collections.Counter(i['offer']for i in items if i['offer']))
    return r,out
def store_json(path,d):save(ROOT/'checks'/path,d)
def collect():
    r,objs=enumerate_results();q={k:pilot(k)for k in NAMES}
    import stepfigure
    r['steps']=stepfigure.build()
    reviewed=load(ROOT/'checks/view10_scores.json')
    r['review10']=reviewed
    groups=load(ROOT/'checks/bands.json');r['band_overview']=groups['summary']
    for z in r['sites']:
        site=reviewed['sites'][z['site']]
        z.update(n10=len(site['selected']),p10=site['review']['mixed']['rates'][0])
        recap=load(ROOT/'batch'/z['site']/'review_view.json')
        for row in objs:
            if row['site']!=z['site']:continue
            k=row['code'];changes=recap['thresholds'].get(k,{})
            row['active10']=k in site['selected']
            row['support']=groups['sites'][z['site']].get(k)
            if row['offer'] and not row['active10']:
                reasons=changes['failed']
                detail=next((r for r in reasons if r[0]=='review' and r[1]==80),None)
                if not detail and reasons:detail=reasons[0]
                row['changes']=dict(role=detail[0],threshold=detail[1],**changes['transitions'][detail[0]][str(detail[1])]) if detail else {}
    need(sum(z['active10']for z in objs)==reviewed['selected'],'10 visibility')
    store_json('reader_audit.json',dict(sites=r['sites'],count=len(objs),paired=r['unweighted'],partitions=r['regular'],seams=r['seams'],views=sum(len(c['frames'])for c in q.values()),bins=sum(c['bins']for c in objs if c['kind']=='building'),band_details={k:x['bands']for k,x in q.items()}))
    print('READER',r['buildings'],r['options'],len(objs),r['cases_by_method'],len(r['seams']),flush=True)
    return r,objs,q
