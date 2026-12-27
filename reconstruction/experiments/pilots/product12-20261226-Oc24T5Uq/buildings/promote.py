"""Choose a passing proposal or leave the original. Scene-wide simultaneous collision replay."""
from trials import *
def priority(t):
    d=t['measured'];r=t['rays']['totals']['all']
    return (d['overall']['mean_clipped_1m'],r['new_free']-r['old_free'],-(r['new_near']-r['old_near']),t['n_f'],t['mode'])
def compact_row(t):
    obj={k:t.get(k)for k in ('mode','generated','eligible','method','reasons','better','sha256','issue','file')}
    if t['generated']:
        r=t['rays']['totals']['all']
        obj.update(score=t['measured']['overall'],roof=t['measured']['roof'],wall=t['measured']['wall'],n_f=t['n_f'],
                   overall_rays=r,primary_rays=t['rays']['totals']['primary'],review_rays=t['rays']['totals']['review'],new_blocks=t['rays']['new_blocks'],
                   violations={k:a['violations']for k,a in t['precision'].items()},neighbors=t['neighbors']['intersections'])
    return obj
def publish(site,root,dest,service=BASE):
    idx=load(root/'reviews'/site/'ready.json');dst=dest/site
    need(not dst.exists(),'new release required')
    t=Terrain(site);need(t.version==idx['terrain_sha'],'terrain mismatch')
    baseline=inventory(site,service)
    need(set(idx['ids'])==set(k for k,r in baseline.items()if r['kind']=='building'),'missing building')
    rows={};active=baseline.copy();picks={}
    for k in idx['ids']:
        path=root/'reviews'/site/(k+'.json');u=load(path)
        need(u['base_sha']==sha(service/site/(k+'.npz')),'baseline mismatch')
        eligible=sorted([h for h in u['trials']if h['eligible']],key=priority)
        row=rows[k]=dict(id=k,site=site,review=str(path),review_sha=sha(path),base_sha=u['base_sha'],base=u['base'],observations=u['observations'],
              trials=[compact_row(h)for h in u['trials']],replace=False,reasons=list(dict.fromkeys(n for tr in u['trials']for n in tr['reasons'])))
        if eligible:
            p=eligible[0];need(sha(p['file'])==p['sha256'],'updated trial file')
            active[k]=read(p['file']);picks[k]=p
    concurrent=scan(active)
    bad=set()
    for h in concurrent['intersections']:
        for k in (h['a'],h['b']):
            if k in picks:bad.add(k)
    for k in bad:
        active[k]=baseline[k];rows[k]['reasons']=['cross_trial_contact'];picks.pop(k)
    final=scan(active)
    need(not any(x['a'] in picks or x['b'] in picks for x in final['intersections']),'post-swap collision')
    published=[]
    for k,p in picks.items():
        m=active[k]['meta'];m.update(scope='Passed geometric, 3D, road and free-space gates; Blender and RT checks pending external integration',
                basis='rank by same-domain 3D mean clipped at 1m, then visibility and fewer triangles',gate_4='see integration QA')
        output=emit(dest,active[k]);new=read(output);need(new['oid']==k and np.array_equal(active[k]['v'],new['v']) and np.array_equal(active[k]['evidence'],new['evidence']),'release bytes')
        row=rows[k];row.update(replace=True,method=p['method'],mode=p['mode'],reasons=p['better'],sha256=sha(output))
        published.append(dict(id=k,kind='building',sha256=sha(output),method=p['method'],group_counts=m['group_counts'],bbox=bbox(active[k]),groups=int(np.max(active[k]['groups'])),n_f=len(active[k]['f'])))
    save(dst/'decisions.json',dict(site=site,base=str(service),terrain_sha=t.version,count=len(rows),n_swap=len(published),
            checks='point and fixed model-ray gates only, geometry-level approval, integration QA separate',decisions=list(rows.values()),
            simultaneous=concurrent,post=final))
    save(dst/'ready.json',dict(site=site,base=str(service),terrain_sha=t.version,objects=published,n=len(published),
         n_source=len(rows),decision_sha=sha(dst/'decisions.json'),status='geometry-level release, retained IDs stay in stage one'))
    print(site,len(rows),'adopted',len(published),'joint rejection',len(bad),'old collisions',len(final['intersections']),Counter(r['method']for r in published))
if __name__=='__main__':
    source,destination,*sites=sys.argv[1:];root=M/source;target=M/destination
    need(target.parent.resolve()==M or target.parent.parent.resolve()==M,'destination scope')
    for s in sites:publish(s,root,target)
