"""Audit matching and local reconstruction without changing the baseline."""
from coreio import *
from scipy.spatial.transform import Rotation
def unit(record,missing):
    found={};numeric={}
    details=[]
    for q in record:
        for k,v in q.items():
            rows=v['observations'];t=v['transform']
            real=[r for r in rows if r['resolved']]
            entry=dict(common=t['anchors'],tests=t.get('tests',0),centers=t.get('center'),angles=t.get('angle'),reprojection=v['mean_reprojection_px'],localized=len(real))
            details.append(entry)
            for r in real:
                code=r['name']
                require(code in missing,'target drift')
                numeric[code]=max(numeric.get(code,0),r['points'])
                if not r['supported']:continue
                require(t['ok'] and t['anchors']>=8 and t['center']['p90']<=.5 and t['angle']['p90']<=1.5 and v['mean_reprojection_px']<=2.5 and r['spread']>=.03 and r['points']>=40,'ineligible pose')
                require(code not in found,'ambiguous local component')
                found[code]=r
    return dict(models=details,diagnostic=len(found),localized=len(numeric),points=numeric),found
def assess(work,name,source,missing):
    f=work/name/'summary.json'
    d=load(f);require(d['main_hash']==source and sorted(d['missing'])==sorted(missing),'wrong source')
    q=d.get('results',[e['results'] for e in d.get('episodes',[])])
    result,m=unit(q,missing)
    require(sorted(m)==sorted(d['usable']),'invalid pose count')
    result.update(source=sha(f),name=name)
    return result,m
def compare(a,b):
    joint=sorted(a.keys()&b.keys());center=[];angle=[]
    for k in joint:
        center.append(np.linalg.norm(np.subtract(a[k]['C'],b[k]['C'])))
        angle.append(np.rad2deg(Rotation.from_matrix(np.array(a[k]['R'])@np.array(b[k]['R']).T).magnitude()))
    return dict(joint=len(joint),only_a=sorted(a.keys()-b.keys()),only_b=sorted(b.keys()-a.keys()),center=stats(center),angle=stats(angle))
def summarize(directory,group_a,group_b):
    root=directory/'local_recovery'
    main=sha(directory/'models.json')
    missing=load(directory/'models.json')['missing']
    require(missing and len(group_a)==len(group_b)==3,'diagnostic configuration')
    pa,pb=[load(root/n[0]/'plan.json') for n in [group_a,group_b]]
    require({k:v for k,v in pa.items() if k!='side'}=={k:v for k,v in pb.items() if k!='side'},'different experiment')
    require(pa['source']==load(directory/'source.json')['digest'] and pa['aligned']==sha(directory/'alignment.json'),'wrong map')
    reports=[];results=[]
    for g,p in [(group_a,pa),(group_b,pb)]:
        records=[]
        for label in g:
            metrics,values=assess(root,label,main,missing)
            records.append(metrics)
        reports.append(dict(size=p['side'],records=records))
        results.append(values)
    comp=compare(*results)
    out=dict(primary=main,runs=reports,comparison=comp,count=len(missing),baseline=load(directory/'models.json')['registered'],unchanged=True)
    require(main==sha(directory/'models.json'),'baseline changed')
    save(directory/'diagnostics/local_check.json',out)
    log('diagnostic controls',[[q['diagnostic'] for q in v['records']]for v in reports],comp)
if __name__=='__main__':summarize(path_for(*sys.argv[1:3]),sys.argv[3:6],sys.argv[6:9])
