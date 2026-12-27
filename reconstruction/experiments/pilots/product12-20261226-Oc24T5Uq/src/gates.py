"""Consolidate actual bundle checks. Successful audit and product acceptance are different states."""
from core import *
from collections import Counter
import sys
release=P/'outputs/release';qa=P/'qa/release';assets=P/'objects/runs/final4h';terrain=load(P/'terrain/qa/terrain_summary.json')
def scene(s,n):
    name='stage'+str(n);t=release/name/s;r=t/'rt'
    m=load(r/'manifest.json');file=sha(r/'manifest.json')
    ref=P/'work/extracted/release'/s/name
    b=load(t/'blend_check.json');a=load(t/'rt_check.json')
    newb=load(qa/'standalone_blender'/(s+'_'+name+'.json'));newa=load(qa/'standalone'/(s+'_'+name+'.json'))
    req(file==b['manifest_sha256']==a['file_sha256']['manifest.json']==sha(ref/'rt/manifest.json')and sha(ref/'model.blend')==b['model_sha256']==sha(t/'model.blend'),'cold bundle')
    req(newb==b and newa['passed']and newa['roundtrip_m']<.001 and newa['stage']==n and newa['site']==s,'reopen')
    req(a['scope']=='scene'and a['status']==b['status']=='pass' and a['all_positions_bitwise']and a['all_indices_bitwise']and a['version']=='2.2.0'and not a['merge_shapes'],'physical load')
    req(m['object_count']==a['mesh_id_count']==b['full']==newa['objects']and a['faces']==m['faces']==b['rt_faces'],'scene identity')
    req(m['mode']=='welded'and m['solver_options']==dict(edge_diffraction=False,diffraction=True),'edge policy')
    test=load(qa/name/(s+'.json'));req(test['manifest']==file,'wrong geometric audit')
    geom=test['summary'];defects=[x['id'] for x in test['items'] if not x['watertight']or x['self_crossings']or x['open']or x['nonmanifold']]
    req(not defects and not geom['all']['components']and not geom['all']['without_eave'],'shell edge or self-intersection')
    req(not any(geom['changed'][k]['violations']for k in ('roof','wall')),'promoted warped roof or wall')
    solids=[x['solid']for x in m['entities'].values()if x['kind']!='terrain']
    req(len(solids)==a['solids']and all(not z['open_edges'] and not z['non_manifold_edges']and not z['repeated_direction']and z['signed_volume_m3']>0 for z in solids),'edge incidence')
    obj=load(assets/'out'/s/'ready.json')
    req(m['assembly_receipts']['objects']==sha(assets/'out'/s/'ready.json')and all(m['entities'][q['id']]['source_hash']==q['sha256'] for q in obj['objects']),'object substitution')
    h=load(P/'qa/geo'/(s+'.json'))['verification']
    req(h['gate_pass'] and h['maximum_m']<.001 and sha(r/'geo_transform.json')==sha(P/'inputs'/s/'geo_transform.json'),'location')
    return dict(shapes=m['object_count'],entities=m['entity_count'],solids=len(solids),models=geom['all']['n'],updates=geom['changed']['n'],faces=m['faces'],
        tags=b['kinds'],edits=b['edits'],max_vertex_m=b['max_vertex_m'],coord_max_m=h['maximum_m'],physical_shapes_excluded_in_test=newa['removed'],
        manifest=file,terrain_hash=m['entities']['Terrain']['source_hash'],blender_hash=b['model_sha256'],body_check=geom,
        roof_failures={x['id']:x['patches']['roof']['peak_m']for x in test['items']if x['type']=='building' and x['patches']['roof']['over_1mm']},
        cold_open=True)
def sight(s,ref):
    root=P/'qa/clear4h'/s
    q=load(root/'results.json');u=load(root/'support_exact.json')
    req(q['mesh']==ref['terrain_hash']==terrain['geometry']['sites'][s]['sha'],'sight lines and contact')
    req(u['source']==sha(root/'hits.npz')and u['result']==sha(root/'support_exact.npz'),'sight votes')
    out={'tested':q['total'],'cameras':q['frames']}
    for k,g in q['candidates'].items():
        out.update({k+'_'+f:g[f]for f in ('rays','early','inferred_or_fill')})
        out[k+'_supported']=u['counts']['wall'if k=='wall_foot'else k]['flagged']
    req(sum(p['rays']for p in q['candidates'].values())==q['total'],'sight count')
    v=terrain['g2_full'][s]
    out.update(dry_early=v['estimated_nonwater']['total'],dry_strong=v['estimated_nonwater']['first_strong'],dry_confirmed=v['estimated_nonwater']['first_peer_end3'],wet_early=v['estimated_water']['total'],wet_confirmed=v['estimated_water']['first_peer_end3'])
    return out
def ground(s,ref,backend):
    g=load(qa/backend/(s+'.json'))
    req(g['manifest']==ref['manifest']and g['terrain_source']==ref['terrain_hash']and g['geometry_pass']and g['all_faces_reassembled_once'],'ground proof')
    req(g['independent_check']['miss']==0 and not g['internal_open_edges']and not g['nonmanifold_edges'],'ground coverage')
    keys=['n','piece_misses','master_misses','miss_only_in_pieces','delta_over_mm']
    row=dict(faces=g['faces'],vertical=g['vertical_connectors'],centroids=g['centroid_rays'],centroid_misses=g['centroid_misses'],area_m2=g['projected_area_m2'],
         exact_hits_on_misses=g['independent_check']['hits'],raw_pass=int(g['passed']))
    for name,k in [('through_','seam_tests'),('local_','local_seam_tests')]:
        row.update({name+f:sum(t[f]for t in g[k].values())for f in keys})
    return row
def physical(s,ident,ref):
    history=[]
    for run in ('probes','fan'):
        f=qa/run/(s+'.json')
        if not f.is_file():continue
        t=load(f);req(t['manifest_sha256']==ref['manifest']and t['scope']=='scene'and t['version']=='2.2.0'and not t['config']['edge_diffraction'],'experiment')
        if ident not in t['objects']:continue
        trial=dict(source=run,backend=t['variant'],frequency_hz=t['frequency_hz'])
        for g in t['objects'][ident]:
            role=g['type'];a=g['attempts']
            success=g['pass_physics']
            trial[role]=dict(passed=success,attempts=len(a))
            if success:
                chosen=a[-1];hits=chosen['results'];p=chosen['probe']
                req(p['test']==role and [x['seed']for x in hits]==[42,73],'independent seeds')
                for x in hits:
                    m=x['best']
                    req(x['pass_physics']and m['id']==ident and m['type_code']==(1 if role=='specular'else 8)and np.isfinite(m['gain_db'])and m['distance_to_target_m']<=.02 and abs(m['length_error_m'])<=.02 and not x['free_edges'],'probe')
                trial[role].update(geometry=p,values=[x['best']for x in hits])
        history.append(trial)
    ok=any(x['specular']['passed']and x['diffraction']['passed']for x in history)
    return dict(site=s,id=ident,history=history,passed=ok)
def run():
    stack={}
    for n in (1,2):
        name='stage'+str(n);a={s:scene(s,n)for s in sites}
        mix={k:sum(x[k]for x in a.values())for k in ('shapes','entities','solids','models','updates','faces','edits')}
        mix.update({k:max(x[k]for x in a.values())for k in ('coord_max_m','max_vertex_m')})
        mix['nonplanar']=sum(len(x['roof_failures'])for x in a.values())
        mix['aux_nonplanar']=sum(len(x['body_check']['auxiliary']['roof']['violations'])for x in a.values())
        for k in ('roof','wall'):mix[k+'_max_on_updates_m']=max(x['body_check']['changed'][k]['peak_m']for x in a.values())
        stack[name]=dict(summary=mix,sites=a)
    for k,fn in [('sight',sight),('cpu',lambda s,r:ground(s,r,'cpu')),('gpu',lambda s,r:ground(s,r,'gpu_ground'))]:
        rows={s:fn(s,stack['stage1']['sites'][s])for s in sites}
        stack[k]=dict(sites=rows,summary={field:sum(row[field]for row in rows.values())for field in next(iter(rows.values()))})
    probes=[physical(s,i,stack['stage2']['sites'][s])for s,ids in load(P/'tests/representatives.json').items()for i in ids]
    req(len(probes)>0 and all(x['passed']for x in probes),'path tests')
    stack['probes']=probes
    d=load(qa/'contrast.json');porch=load(qa/'porch.json')
    req(d['passed'] and d['parent']==stack['stage2']['sites'][d['site']]['manifest']and all(not v['off']['pass_physics']and v['on']['pass_physics']for v in d['probes']if v['type']=='diffraction'),'edge experiment')
    req(porch['passed']and all(g['manifest']==stack['stage'+str(g['stage'])]['sites'][porch['site']]['manifest']for g in porch['physical_scenes']),'porch controls')
    pack=load(release/'packages/packages.json');req(set(pack)==set(sites),'site list')
    for s,v in pack.items():
        req(v['verified']and sha(release/'packages'/(s+'.zip'))==v['sha256']and v['updated']==stack['stage2']['sites'][s]['updates'],'package or decision drift')
    stack['packages']=pack
    ass=load(assets/'qa/summary.json')
    req(load(assets/'run.json')['complete']and load(assets/'run.json')['passed'],'asset tests')
    for k in ('settled','lod22'):
        x=load(assets/'qa/cross'/k/'summary.json');req(x['complete']and x['clear']and set(x['sites'])==set(sites)and not x['errors'],'collisions')
    heart=ass['trees']['crown_clearance_m'];pier=load(assets/'qa/village_farm_bridge.json')
    dam=terrain['geometry']['sites']['reservoir']['dam'];v=ass['contacts']
    req(v['nominal_m']['max']<=.06 and v['whole_tire_m']['max']<=.06 and v['whole_tire_m']['min']>=0 and 2<=heart['min']<=heart['max']<=3 and pier['interior_gap_m']>0 and not dam['submerged_groups'],'assembly')
    hard=terrain['geometry']['hard'];req(hard['tests']==len(sites)*2==hard['conditioned']==hard['harmonic'],'hard ground group')
    absr=load(P/'buildings/historical4h/summary.json')['sites']['all']
    req(absr['n']==stack['stage2']['summary']['models']and absr['adopted']==stack['stage2']['summary']['updates']and not absr['totals']['added_vs_original_scene_serious'] and not absr['totals']['added_vs_joint_neighbors_serious'],'added severe obstruction')
    stack['new_and_old']=absr['totals']
    stack['gates']=dict(stage1=dict(topology='pass',clearance='unresolved' if stack['sight']['summary']['dry_confirmed']+stack['sight']['summary']['wet_confirmed']+stack['sight']['summary']['wall_foot_supported']+stack['sight']['summary']['wheel_supported'] else 'further_review',hard_ground='pass_grouped',assembly='pass',dual_import='pass'),
        stage2=dict(all_main_geometry='fail'if stack['stage2']['summary']['nonplanar'] else 'pass',accepted_geometry='pass',automatic_replacement='pass_for_updates',new_severe_block='pass_for_updates',usability='pass_for_representatives'),
        overall_stage1=False,overall_stage2=False,scope='Existing 7 scenes only. Intrinsic modeling evidence and selected links, no independent ground truth or channel calibration.')
    save(qa/'gates.json',stack)
    for key in ['stage1','stage2','sight','gpu','cpu']:print(key,stack[key]['summary'])
    print(stack['gates'])
if __name__=='__main__':run()
