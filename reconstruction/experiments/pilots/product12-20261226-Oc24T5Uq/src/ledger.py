"""Derive a complete ID ledger without dropping frozen buildings, failures or tiny gains."""
from core import *
from collections import Counter
import argparse,csv
def summarize(rows):
    new=[r for r in rows if r['updated']]
    old=[r for r in rows if not r['updated']]
    methods=Counter(r['method']for r in new)
    den=Counter(t for r in old for t in r['reason'])
    out=dict(n=len(rows),updated=len(new),frozen=len(old),choice_reasons=den,methods=methods,
        fewer_faces=sum(r['new_faces']<r['old_faces']for r in new),more_faces=sum(r['new_faces']>r['old_faces']for r in new),
        no_clear_support=sum(not r['roof_n']for r in rows),clue_points=sum(r['clues']for r in rows),
        no_wall_support=sum(r['wall_n']<12 for r in new),candidates=sum(r['attempted']for r in rows),created=sum(r['generated']for r in rows))
    for family,domain in [('all',rows),('upgraded',new)]:
        stats={}
        for what in ['roof','wall','overall']:
            group=[r for r in domain if r[what+'_n']]
            n=sum(r[what+'_n']for r in group)
            if not n:stats[what]=dict(n=0);continue
            weight=lambda name:sum(r[what+'_n']*r[what+name]for r in group)/n
            s=dict(n=n,evaluable=len(group),base_m=weight('_old'),new_m=weight('_new'),
              old_30=sum(r[what+'_old30']for r in group)/n,new_30=sum(r[what+'_new30']for r in group)/n)
            s.update(lower=sum(r[what+'_new']<r[what+'_old']for r in group),higher=sum(r[what+'_new']>r[what+'_old']for r in group),
                lower_over2mm=sum(r[what+'_new']<r[what+'_old']-.002 for r in group),higher_over2mm=sum(r[what+'_new']>r[what+'_old']+.002 for r in group),
                lower_30=sum(r[what+'_new30']<r[what+'_old30']for r in group),
                higher_p90=sum(r[what+'_new90']>r[what+'_old90']for r in group))
            stats[what]=s
        out[family]=stats
    out['rays_for_updates']={k:sum(r[k]for r in new)for k in ['rays','old_near','new_near','added_in_free','released','correctly_removed','lost_to_void','serious','confirmed_far_rays']}
    return out
def section(site,base,overlay,assembled=False):
    b=base/site;d=overlay/site
    br=load(b/'ready.json');er=load(d/'ready.json')
    req(er['terrain_sha']==br['terrain_sha'] and er['site']==br['site']==site,'input chart')
    req(er['decision_sha']==sha(d/'decisions.json'),'decision digest')
    from ground_link import current
    proof=current(site,load(d/'decisions.json'),er,br,br['terrain_sha'])
    decisions=proof['decisions']
    src={q['id']:q['sha256']for q in br['objects']if q['kind']=='building'}
    dst={q['id']:q['sha256']for q in er['objects']}
    req(set(src)=={r['id']for r in decisions}and len(src)==len(decisions)==er['n_source'],'coverage')
    req(set(dst)=={r['id']for r in decisions if r['replace']}and len(dst)==er['n'],'update IDs')
    if assembled:
        root=Path(assembled)
        p,q=[load(root/k/site/'rt/manifest.json')for k in ('stage1','stage2')]
        req(q['building_updates']==sorted(dst)and not p['building_updates'],'automatic activation')
        req(q['entity_count']==p['entity_count']and q['object_count']==p['object_count']and set(p['entities'])==set(q['entities']),'entity preservation')
        req(p['terrain']==q['terrain'],'context ground')
        for m in (p,q):
            req(m['entities']['Terrain']['source_hash']==br['terrain_sha'],'terrain source')
            req(m['assembly_receipts']['building']==sha(b/'ready.json'),'building receipt')
        req(q['assembly_receipts']['replacement']==sha(d/'ready.json') and q['building_decision_sha256']==er['decision_sha'],'effective decision receipt')
        if 'recheck_sha'in proof:req(q['decision_terrain_replay']=={k:proof[k]for k in ('source_terrain_sha','terrain_sha','recheck_sha')},'missing recheck in export')
        for key,o in p['entities'].items():
            later=q['entities'][key]
            req(later['source_hash']==dst.get(key,o['source_hash']),'unrecognized physical change')
            if key in src:req(o['source_hash']==src[key],'baseline hash mismatch')
        for a in [p,q]:
            ids=[row['id']for row in a['objects']if row['kind']=='building']
            req(len(ids)==len(src)and set(ids)==set(src),'one shape per building')
    rows=[]
    for a in decisions:
        k=a['id'];tr=a['trials'];change=a['replace']
        req(a['base_sha']==src[k]==sha(b/(k+'.npz')),'incorrect parent')
        req(sha(a['review'])==a['review_sha'],'review integrity')
        obs=a['observations'];samples=obs['fixed_samples']
        ref=a['base']
        with np.load(b/(k+'.npz'),allow_pickle=False)as m:faces=len(m['f'])
        row=dict(site=site,id=k,updated=bool(change),reason=a['reasons'],method=a.get('method','')or'',mode=a.get('mode','')or'',
            attempted=len(tr),generated=sum(bool(t['generated'])for t in tr),noise=obs['noise_m'],clues=ref['cues']['n'],
            old_faces=faces,new_faces=faces,support=samples['sha'],base_sha=src[k],current_sha=dst.get(k,src[k]),observation_count=samples['points'],
            trial_status=[dict(mode=t.get('mode'),method=t.get('method'),generated=t.get('generated'),eligible=t.get('eligible'),reasons=t.get('reasons'),issue=t.get('issue'))for t in tr])
        trial=None
        if change:
            req(sha(d/(k+'.npz'))==a['sha256']==dst[k],'filename mismatch')
            opts=[t for t in tr if t['eligible']and t['mode']==a['mode']and t['method']==a['method']]
            req(len(opts)==1,(site,k,'ambiguous selected geometry'))
            trial=opts[0]
            req(trial['generated']and not trial['reasons']and not trial['neighbors']and not trial['new_blocks']['serious']and not any(trial['violations'].values()),(site,k,'hard gate'))
            with np.load(d/(k+'.npz'),allow_pickle=False)as m:row['new_faces']=len(m['f'])
            req(row['new_faces']==trial['n_f'],'geometry count changed')
            row.update(serious=trial['new_blocks']['serious'],confirmed_far_rays=trial['new_blocks']['confirmed_far_rays'])
            for item in ['valid','old_near','new_near','added_in_free','released','correctly_removed','lost_to_void']:
                row[item if item!='valid'else'rays']=trial['overall_rays'][item]
        for name in ('roof','wall','overall'):
            old=ref[name];new=old if trial is None else trial['score'if name=='overall'else name]
            req(old['n']==new['n'],(site,k,name,'evaluation area changed'))
            row[name+'_n']=old['n']
            for heading,x in [('_old',old),('_new',new)]:
                for token,y in [('','mean_clipped_1m'),('90','p90'),('30','m30')]:row[name+heading+token]=x.get(y)
            if change and name!='overall'and old['n']>=12:
                req(new['mean_clipped_1m']-old['mean_clipped_1m']<=row['noise']+1.e-9,(site,k,name,'noise envelope'))
        if change:
            req(row['overall_n']>0 and row['rays']>0 and row['roof_n']>=12,(site,k,'insufficient target coverage'))
            row['structural']=[k0 for k0 in trial['better']if not k0.startswith('lower_3d')]
            row['strict_evidence']=row['overall_new']<row['overall_old']or bool(row['structural'])
        rows.append(row)
    return rows
def run(base,overlay,out,root=None,keys=None):
    summary={};data=[]
    for site in keys or sites:
        rows=section(site,base,overlay,root)
        summary[site]=summarize(rows);data+=rows
        print(site,len(rows),summary[site]['updated'],[x['id']for x in rows if x.get('strict_evidence')is False],flush=True)
    summary['total']=summarize(data)
    bad=[(a['site'],a['id'])for a in data if a.get('strict_evidence')is False]
    save(out/'summary.json',summary);save(out/'ledger.json',data)
    fields=sorted(set().union(*(x.keys()for x in data))-{'site','id','updated','trial_status'})
    with (out/'ledger.csv').open('w',encoding='utf-8-sig',newline='')as g:
        w=csv.DictWriter(g,fieldnames=['site','id','updated']+fields,extrasaction='ignore');w.writeheader();w.writerows(data)
    if bad:raise ValueError(('no overall improvement or structure',bad))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('base',type=Path);ap.add_argument('overlay',type=Path);ap.add_argument('out',type=Path);ap.add_argument('--root',type=Path)
    ap.add_argument('--sites',nargs='+',choices=list(sites));q=ap.parse_args();run(q.base,q.overlay,q.out,q.root,q.sites)
