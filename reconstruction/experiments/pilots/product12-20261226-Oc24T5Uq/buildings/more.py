"""Additional retrieval for difficult roofs. This leaves initial decisions immutable."""
from trials import *
from lattice import synthesize
from caps_local import recover
import traceback
def alternative(c,mode,objects):
    q=c['q'];t=c['t']
    x=recover(c,mode)if mode in ("local","seat","complete","carve")or mode.startswith(("edge","preserve_"))else synthesize(c,mode)
    meta=x['meta'];spec=meta['fit']
    prior,records=coherent(q)
    analytic_n=len(spec['planes'])
    if prior['roof']['violations'] and spec['panels']<prior['roof']['groups']/3:
        spec.update(resolved_rough_surface=True,supported_analytic_plane_n=analytic_n,
                    source_rough_violations=prior['roof']['violations'],source_groups=prior['roof']['groups'])
    meta.update(source=str(BASE/q['site']/(q['oid']+'.npz')),source_sha=sha(BASE/q['site']/(q['oid']+'.npz')),source_p1=q['meta']['source'],
           source_parts=q['meta']['parts'],method=mode,profile_family=spec['kind'],observation_sha=c['description']['fixed_samples']['sha'])
    collision=check_neighbors(x,objects)['intersections']
    if collision and max(z['volume_m3']for z in collision)<.25 and all(objects[z['b']]['kind']=='building'for z in collision):
        x=clipping(x,[objects[z['b']]for z in collision],t)
    x,post=reseat(x,t);x['meta']['post_seat']=post
    return x
def process(s,ids,root):
    objs=inventory(s);t=Terrain(s);info=cache(s)
    for k in ids:
        q=objs[k];c=fixed(q,t,info);reference(c,objs)
        orig=shape_stats(q,c,c['old'])[0]
        modes=['learn','learn_valley']
        f=SIX/s/'objects'/k/'adaptive/full.json'
        if f.exists() and load(f)['shape']['kind']=='compound_hip':modes[:0]=['compound','compound_valley']
        modes=(os.getenv('P12_ALT')or ' '.join(modes)).split()
        r=[]
        for mode in modes:
            try:
                x=alternative(c,mode,objs)
                result=score(c,x,orig,objs,root,mode)
                print(s,k,mode,x['meta']['fit']['panels'],len(x['f']),[round(m['overall']['mean_clipped_1m'],3)for m in (orig,result['measured'])],result['reasons'])
            except Exception as issue:
                result=dict(mode=mode,generated=False,eligible=False,reasons=['generation'],issue=str(issue)[:1200],traceback=traceback.format_exc()[:3000])
                print(s,k,mode,'failed',repr(issue)[:150])
            r.append(result)
        save(root/'reviews'/s/(k+'.json'),dict(site=s,id=k,observations=c['description'],base=orig,base_sha=sha(BASE/s/(k+'.npz')),terrain=t.version,trials=r))
if __name__=='__main__':
    root=M/sys.argv[1]
    for name in sys.argv[2:]:
        s,*ids=name.split('/')
        if not ids:
            rows=load(M/'lod22'/s/'decisions.json')['decisions']
            ids=[a['id']for a in rows if not a['replace'] and a['base']['roof']['n']>=48]
        process(s,ids,root)
