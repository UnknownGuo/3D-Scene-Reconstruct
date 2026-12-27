"""Propose, document and score all buildings; no implicit swap on failure."""
from pieces import *
from rayproof import *
from precision import *
from seam import clipping
from seat import reseat
from fuse import joined
from time import monotonic
def decision(q,c,res,before):
    blockers=[];m=res['measured'];old=before;spec=q['meta']['fit'];prec=res['precision']
    for name in ('roof','wall'):
        if prec[name]['violations']:blockers.append('not_planar_'+name)
    if max([u['deviation_m']for u in spec.get('source_planes',[])]+[0.])>.001:blockers.append('unflattened_source_patch')
    if q['meta']['quality']['duplicate_positions']or q['meta']['quality_float32']['duplicate_positions']:blockers.append('duplicate_vertex')
    if spec.get('sagitta_limit',0.)>.001:blockers.append('coarse_curved_span')
    if res['neighbors']['intersections']:blockers.append('neighbor_intrusion')
    if res['foot']['added_ground']['road']or res['foot']['added_ground']['wet']:blockers.append('road_or_water_occupation')
    t=res['rays']['totals']['all']
    if not t.get('valid'):blockers.append('no_calibrated_depth')
    if res['rays']['new_blocks']['serious']:blockers.append('corroborated_free_space_block')
    if res['foot']['retracted']>.25 and not (res['foot']['released'].get('proof',{}).get('observed',0) or t.get('correctly_removed',0)>=8):blockers.append('unsupported_retraction')
    if res['foot']['added']>.25 and m['wall']['n']<12:blockers.append('unsupported_expansion')
    noise=c['description']['noise_m']
    if noise is None or m['roof']['n']<12:blockers.append('insufficient_roof_grounding')
    good=[]
    for key in ('roof','wall'):
        if m[key]['n']<12:continue
        delta=m[key]['mean_clipped_1m']-old[key]['mean_clipped_1m']
        if noise is not None and delta>noise:blockers.append(key+'_outside_noise')
    if m['overall']['n']and noise is not None:
        if m['overall']['mean_clipped_1m']<old['overall']['mean_clipped_1m']:good.append('lower_3d_residual')
        if os.environ.get('P12_RULES')!='stage4' and m['roof']['n'] and m['roof']['mean_clipped_1m']<old['roof']['mean_clipped_1m']-.005:good.append('lower_3d_roof_residual')
        if os.environ.get('P12_RULES')=='stage4' and spec.get('resolved_rough_surface') and spec.get('supported_analytic_plane_n',0)>0:
            good.append('measured_planes_replace_nonplanar_interpolation')
        if spec.get('n_lights')and spec.get('sagitta_limit',1)<.001:good.append('periodic_vault_and_lights')
        if spec['kind']=='terrace' and m['roof']['n'] and m['roof']['p90']<old['roof']['p90']:good.append('measured_lower_terrace')
        if t['released']>t['added_in_free']+8 and res['foot']['retracted']>.25:good.append('false_wall_retracted')
    if not good:blockers.append('no_supported_improvement')
    return dict(eligible=not blockers,reasons=blockers,better=good,measured_noise_m=noise,material='unchanged proxy',gate4='requires integration reopening and independent RT load')
def score(c,q,prev,objs,root,mode):
    # No evaluator shortcuts for the retained baseline: same old samples, before any new trial.
    key=q['oid'];site=q['site'];meta=q['meta']
    precision,patch=coherent(q,True)
    metrics,ids,Q,d=shape_stats(q,c)
    source=proven_faces(q,c,ids,Q,d)
    rays=stats(c,q);foot=footprint(q,c);nb=check_neighbors(q,objs)
    result=dict(mode=mode,method=meta['fit']['kind'],generated=True,measured=metrics,precision=precision,rays=rays,foot=foot,neighbors=nb,evidence=source,
                quality=meta['quality'],quality_float32=meta['quality_float32'],groups=meta['group_counts'],n_f=len(q['f']))
    verdict=decision(q,c,result,prev);result.update(verdict)
    meta.update(precision=precision,decision=verdict,scope='development modeling evidence; geometric candidate; integration not assessed')
    path=emit(root/'meshes'/mode,q);result.update(file=path,sha256=sha(path))
    save(root/'patches'/site/key/(mode+'.json'),patch)
    return result
def run_one(k,site,t,info,objects,root):
    q=objects[k];c=fixed(q,t,info);reference(c,objects)
    before,*_=shape_stats(q,c,c['old'])
    other=check_neighbors(q,objects)
    short=dict(site=site,id=k,observations=c['description'],base=before,base_sha=sha(BASE/site/(k+'.npz')),base_neighbors=other,
        terrain=t.version,scope='building and neighboring structure depth; road occupation from terrain; training data only',trials=[])
    trials=short['trials'];attempt=modes(c)
    for mode in attempt:
        try:
            x=build(c,mode)
            if os.environ.get('P12_RULES')=='stage4' and len(split(x['v'],x['f']))>1:x=joined(x,t)
            collisions=check_neighbors(x,objects)['intersections']
            # Restore previously shared clearances after importing a pre-trim archive.
            # A material footprint expansion remains a rejection.
            if collisions and max(z['volume_m3'] for z in collisions)<.25 and all(objects[z['b']]['kind']=='building' for z in collisions):
                x=clipping(x,[objects[z['b']]for z in collisions],t)
            if os.environ.get('P12_RULES')=='stage4':need(len(split(x['v'],x['f']))==1,'separated components')
            x,closure=reseat(x,t)
            x['meta']['post_seat']=closure
        except (ValueError,RuntimeError,KeyError,AssertionError,sh.errors.GEOSException) as issue:
            trials.append(dict(mode=mode,generated=False,eligible=False,reasons=['generation'],issue=repr(issue)));continue
        result=score(c,x,before,objects,root,mode)
        trials.append(result)
    save(root/'reviews'/site/(k+'.json'),short)
    return short
def run_site(site,root,subset=None):
    t=Terrain(site);info=cache(site);objs=inventory(site);j=monotonic()
    source=sorted(k for k,x in objs.items()if x['kind']=='building')
    need(set(source)==set(info[0]),'same target inventory')
    if subset:source=[k for k in source if k in subset]
    for i,k in enumerate(source):
        if (root/'reviews'/site/(k+'.json')).exists():continue
        review=run_one(k,site,t,info,objs,root)
        print(site,k,'%d/%d'%(i+1,len(source)),round(monotonic()-j,1),[(x['mode'],'/'.join(x['reasons'])or 'ok')for x in review['trials']],flush=True)
    if not subset:
        save(root/'reviews'/site/'ready.json',dict(site=site,n=len(source),ids=source,terrain_sha=t.version,base=str(BASE)))
if __name__=='__main__':
    root=M/sys.argv[1];need(root.parent.resolve()==M,'internal review root')
    for name in sys.argv[2:]:
        site,*subset=name.split('/')
        run_site(site,root,subset)
