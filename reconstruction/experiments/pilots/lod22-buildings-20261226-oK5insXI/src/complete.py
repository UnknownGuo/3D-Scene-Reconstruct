"""Immutable per-scene receipts, full denominators and a machine-readable disposition for every object."""
from foundation import *
from collections import Counter
import csv
SITES=['industrial','vineyard','plymouth','village_farm','b_block','reservoir']
def summarize():
    four=load(ROOT/'four.json');need(four['transfer_experiment'] and not four['promoted'],'precondition')
    seen=set();records=[];site_stats={};sources={}
    for k in list((ROOT/'src').glob('*.py'))+list((ROOT/'src').glob('*.cpp'))+list((ROOT/'config').glob('*.json'))+list(ROOT.glob('*.sh')):
        sources[str(k.relative_to(ROOT))]=digest(k)
    for name in SITES:
        folder=ROOT/'batch'/name;os.chdir(folder)
        status=load('verified.json');images=load('display_book.json');base=load('inventory.json');first=load('transfer.json')
        need(name==images['site']==status['site'] and images['binding']==status['blender']['sha256']==digest('model.blend'),'stale output '+name)
        need(all(digest(src(f))==h for f,h in load('binding.json').items()),'changed source '+name)
        gate=load('join.json');trial=load('review.json');secondary=load('adaptive.json')
        need(set(base)==set(first)==set(trial)==set(gate),'incomplete registry')
        need(set(images['entries'])=={k for k,x in base.items() if x['category']=='building'},'missing view checks')
        consumed=load('consumed.json')
        j=load('job.json');allow={q['name']:q for q in j['frames']if q['role']=='modeling'}
        need(set(consumed)<=set(allow) and all(j['files'][allow[n]['depth']]==r['depth']for n,r in consumed.items()),'camera drift')
        site_stats[name]=dict(inventory=len(base),roles=status['roles'],rt=status['rt'],sha256=status['blender']['sha256'],
             main=status['main'],alternatives=status['alternatives'],options=status['candidates'],n_modeling_used=len(consumed),
             n_rgb=sum('image'in row for row in consumed.values()),display_regressions=[],tested=status['tested'],meshed=status['meshed'])
        for k,c in base.items():
            a=first[k];g=gate[k];r=trial[k];q=secondary.get(k,{});id0=(name,k);need(id0 not in seen,'duplicate');seen.add(id0)
            old=a.get('old',{});main=a.get('main',{});rec=q.get('proposed',{})
            row=dict(site=name,id=k,role=c['category'],pilot=c['pilot']or '',registered=c['registered'],bins=c['n'],upper=c['N'],
                 method=a.get('method',''),initial_geometry=a['mesh_complete'],old_p90_m=old.get('p90'),oof_p90_m=main.get('p90'),
                 initial_legacy_check=a.get('screen_pass'),main_installed=g['main'],candidate=g['alt']or '',candidate_retry=g.get('repartitioned',False),
                 seam_repaired=g.get('precision_repair',False),partitioned=q.get('partition',{}).get('used',False),
                 secondary=q.get('method',''),secondary_p90_m=rec.get('p90'),secondary_allowed=q.get('allowed'),
                 reasons='|'.join(r['reasons']),secondary_reasons='|'.join(q.get('reasons',[])),assembly='|'.join(g['assembly']))
            if c['category']=='building':
                need(c['n']==a.get('main',{}).get('n') and a['fit_complete'] and a['mesh_complete'],'unresolved building trial '+str(id0))
                need(all(f['score_surface']=='mesh'for f in a['folds'])and len(a['folds'])==3,'incomplete folds')
                need(not r['issues'] and not a['issues'],'unresolved execution error')
                e=images['entries'][k]
                if e.get('figure'):
                    for key in e['figure']:
                        need((ROOT/'docs/assets/cases'/(name+'-'+k+'-'+key+'.jpg')).is_file(),'figure absent')
                if g['main']:need(a['screen_pass']and not g['reasons']and not g['issues'],'unsafe adoption')
                for role in ['primary','review']:
                    x=e.get('summary',{}).get(role,{})
                    if x and x['frozen']['n']:
                        y=x.get('enabled',x['actual'])
                        for label,result in [('old',x['frozen']),('main',x['actual']),('on',y)]:
                            row[role+'_'+label+'_rays']=result['n']
                            for h in [30,50,80]:row[role+'_'+label+'_'+str(h)]=result['within'+str(h)]
                            need(result['n']==x['frozen']['n'],'mismatched denominator')
                            if result['within30']<x['frozen']['within30']:
                                site_stats[name]['display_regressions'].append(dict(k=k,layer=label,role=role,n=result['n'],lost=x['frozen']['within30']-result['within30']))
            records.append(row)
        print('SITE',name,'records',len(base),'main',len(status['main']),'options',len(status['candidates']),'view losses',site_stats[name]['display_regressions'],flush=True)
    os.chdir(ROOT)
    need(all(not z['display_regressions']for z in site_stats.values()),'display validation losses require separate review')
    for pilot in four['pilots']:
        store=ROOT/'runs'/pilot;case=load(store/'case.json');scene=ROOT/'batch'/case['site'];k=case['target']
        need(load(store/'blender_check.json')['sha256']==digest(store/'model.blend'),'pilot changed')
        census=load(store/'cv.json');q=load(scene/'transfer.json')[k]
        need(census['scores']['main']['n']==q['n'] and abs(census['scores']['main']['p90']-q['main']['p90'])<1.e-6,'pilot drift '+k)
        need(q['pilot']==pilot and load(scene/'join.json')[k]['alt'],'missing pilot choice')
    a=[x for x in records if x['role']=='building']
    def total(rows,key):return sum(z.get(key,0)or 0 for z in rows)
    def fixed(rows):
        return dict(count=len(rows),rays=total(rows,'review_old_rays'),
              within={z:{k:total(rows,'review_'+z+'_'+str(k))for k in (30,50,80)}for z in ['old','main','on']})
    b=[x for x in a if x['candidate']];active=[x for x in a if x['main_installed']]
    out=dict(scenes=site_stats,objects=len(records),buildings=len(a),main=len(active),options=len(b),options_only=sum(not x['main_installed']for x in b),
             preserved=sum(not(x['main_installed']or x['candidate'])for x in a),roles=Counter(x['role']for x in records),
             bins=total(a,'bins'),registered=sum(x['registered']for x in a),registered_bins=total([x for x in a if x['registered']],'bins'),
             reduced_first_oof_against_frozen=sum(x['oof_p90_m']<x['old_p90_m']for x in a),secondary=sum(bool(x['secondary'])for x in a),
             display=dict(all=fixed(a),options=fixed(b),installed=fixed(active)),paired_views=sum(bool(x.get('review_old_rays'))for x in a),
             rt={key:sum(z['rt'][key]for z in site_stats.values())for key in ('objects','triangles','closed_cars','solver_calls')},
             independent_acceptance=False,promoted=False,verified=True)
    headers=list(dict.fromkeys(k for row in records for k in row))
    with open('buildings.csv','w',newline='',encoding='utf-8-sig')as h:
        w=csv.DictWriter(h,fieldnames=headers);w.writeheader();w.writerows(records)
    save('code.sha256.json',dict(sorted(sources.items())));save('result.json',out)
    print('COMPLETE',out['buildings'],out['bins'],out['main'],out['options'],out['preserved'],out['rt'])
if __name__=='__main__':summarize()
