"""Verify the optional 10-layer copy with the same names, buffers and camera windows as its parent."""
from foundation import *
from thresholds import violations,MODES,HEIGHTS
from collections import Counter
import argparse
def report(mode,rows):
    indices=[r for r in rows if r[mode] and r[mode]['actual']['n']]
    total=sum(r[mode]['actual']['n']for r in indices)
    result=dict(n=total,buildings=len(indices))
    for name in ['frozen','actual','enabled','mixed','primary_only']:
        sums=[0]*3;avg=[0]*3;a=[0]*3;b=[0]*3
        for x in indices:
            base=x[mode]['frozen'];q=x[mode][name]
            need(base['n']==q['n'] and q['n']==q['missing']+q['hits'],'changed fixed projection windows')
            for i,h in enumerate(HEIGHTS):
                t='within'+str(h)
                sums[i]+=q[t];avg[i]+=q[t]/q['n']
                if q[t]<base[t]:a[i]+=1
                if q[t]<x[mode]['actual'][t]:b[i]+=1
        result[name]=dict(within=sums,rates=[n/total if total else None for n in sums],equal=[n/len(indices) if indices else None for n in avg],lost_old=a,lost_main=b)
    need(not any(result['mixed'][idx][i] for idx in ('lost_old','lost_main')for i in range(3)),'new mixed-layer regression')
    return result
def verify(name,ensure=False):
    batch=ROOT/'batch'/name;os.chdir(batch)
    target=batch/'review_view.json'
    if not target.exists()and ensure:
        import thresholds,select_view
        thresholds.run(name);select_view.job(name)
    rec=load(target);original=load('display_book.json')
    need(rec['source_sha256']==original['binding']==digest('model.blend'),'stale viewing input')
    base=load('readlayers.json');ass=load('join.json');m=load('readback.json')
    use=set(rec['selected']);opts={k for k,z in ass.items()if z['alt']}
    need(use<=opts and set(rec['withheld'])==opts-use and not rec['independent_acceptance'],'view selection drift')
    view=base[0]
    if opts:
        stored=ROOT/'checks/review'/name
        actual=load(stored/'readlayers.json')
        need(set(rec['checked'])==use and all(not v['internal']and not v['intersections']for v in rec['checked'].values()),'incomplete contacts')
        need(actual[:9]==base and len(actual)==10,'layer mismatch')
        view=actual[9]
        need(digest('review.blend')==rec['sha256']==load(stored/'blender_check.json')['sha256'],'changed optional copy')
        for f in ['readback.npz','readback.json']:
            need(digest(f)==digest(stored/f),'geometry or metadata changed')
        need(set(base[1])==set(load('rt/manifest.json')['objects']),'EM layer drift')
        need(set(view)-set(base[0])=={q for q in base[8]if m[q]['parent_id']in use},'extra display objects')
    def building(v,k):return sorted(u for u in v if m[u]['cls']=='building' and m[u]['parent_id']==k)
    rows=[];train=[];disabled={};bad=[];counter=Counter()
    for k,z in original['entries'].items():
        scores=z.get('summary',{})
        d=rec['thresholds'].get(k)
        if k in opts:
            failed=violations(scores)
            need(d and clean(failed)==d['failed'] and bool(failed)==(k not in rec['qualified']),'selection mismatch')
            if all(r[0]!='primary'for r in failed):train.append(k)
            if k not in use:
                dropped=next((r for r in failed if r[0]=='review'),None)
                if not dropped and failed:dropped=failed[0]
                disabled[k]=dict(why=dropped,changes=d.get('transitions'))
                if failed:counter.update(d['transitions']['review']['80'])
        # Matching object membership plus byte-identical transforms, mesh arrays,
        # tags and materials makes the original per-target raster exactly reusable.
        want=base[7] if k in use else base[0]
        need(building(view,k)==building(want,k) and building(view,k),'partial display group '+k)
        row=dict(key=name+'/'+k)
        for mode in MODES:
            raw=scores.get(mode,{});a=raw.get('actual');b=raw.get('enabled',a)
            row[mode]=dict(frozen=raw['frozen'],actual=a,enabled=b,mixed=(b if k in use else a),primary_only=(b if k in train else a)) if a else {}
            if a and mode=='review'and k in train:
                if any(b['within'+str(h)]<a['within'+str(h)] for h in HEIGHTS):bad.append(k)
        rows.append(row)
    summary=dict(selected=sorted(use),primary_only=sorted(train),withheld=sorted(disabled),primary_only_review_losses=bad,
         no_extra_contacts=True,viewing_file=rec['candidate_file'],n=len(rows),transition80=counter,
         review=report('review',rows),primary=report('primary',rows))
    return summary,rows
def main(ensure):
    result=load(ROOT/'result.json');sites={};rows=[]
    for name in result['scenes']:
        sites[name],each=verify(name,ensure)
        print('REVIEW10_OK',name,len(sites[name]['selected']),'withheld',len(sites[name]['withheld']),flush=True)
        rows+=each
    need(len(rows)==result['buildings'] and len({r['key']for r in rows})==len(rows),'building inventory')
    totals={k:sum(len(v[k])for v in sites.values())for k in ['primary_only','selected','withheld']}
    stats={m:report(m,rows)for m in MODES}
    a=stats['review'];b=result['display']['all']
    need(a['n']==b['rays'] and a['buildings']==result['paired_views'],'review count')
    for key,other in [('frozen','old'),('actual','main'),('enabled','on')]:
        need(a[key]['within']==[b['within'][other][str(h)]for h in HEIGHTS],'original metric mismatch')
    need(totals['selected']+totals['withheld']==result['options'],'incomplete option view')
    data=dict(**totals,**stats,sites=sites,independent_acceptance=False,source='Combination from existing development geometry and registered camera scores; not an independent validation.')
    save(ROOT/'checks'/'view10_scores.json',data)
    print('LAYER10_QA',totals,a['mixed'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ensure',action='store_true');args=p.parse_args();main(args.ensure)
