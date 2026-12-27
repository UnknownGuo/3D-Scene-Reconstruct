"""Crosswalk independent PLY QA reports with NPZ body role sets. Reports are read-only."""
from trials import *
def run(out):
    d=load(M/'delivery/report.json')
    with (M/'delivery/bodies.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
    table={}
    for stage,prefix in [('stage1','source_'),('stage2','')]:
        index=P/'qa/release'/stage
        if not all((index/(s+'.json')).is_file()for s in SITES):continue
        report={s:load(index/(s+'.json'))for s in SITES}
        sets={};bad=[]
        for role in ('roof','wall'):
            ours={(r['site'],r['id'])for r in rows if r['kind']=='building'and int(r[prefix+role+'_over'])}
            theirs={(s,k)for s in SITES for k in report[s]['summary']['all'][role]['violations']}
            need(ours==theirs,('difference',stage,role,ours^theirs))
            sets[role]=ours
            for s,k in sorted(ours):
                z=next(a for a in report[s]['items']if a['id']==k)['patches'][role]
                q=next(r for r in rows if r['site']==s and r['id']==k)
                need(int(q[prefix+role+'_over'])==len(z['over_1mm']),'group count')
                bad.append(dict(site=s,id=k,role=role,groups=z['over_1mm'],peak_m=z['peak_m']))
        merge=sets['roof']|sets['wall'];need(len(merge)==(d['n_legacy_nonplanar']if prefix else len(d['retained_nonplanar'])),'body count')
        table[stage]=dict(roof=len(sets['roof']),wall=len(sets['wall']),either=len(merge),both=len(sets['roof']&sets['wall']),
                          same_ids_and_counts=True,offenders=bad,sources={s:sha(index/(s+'.json'))for s in SITES})
        print(stage,len(sets['roof']),len(sets['wall']),len(merge))
    need('stage1'in table,'incomplete PLY reports')
    save(out,table)
if __name__=='__main__':run(M/sys.argv[1])
