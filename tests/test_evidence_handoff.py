from pathlib import Path
import shutil

import numpy as np
import pytest

from scratch.m3.qa import portable_scene
from scratch.m3.rf import object_ablation as obj, solve
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.building import handoff


def test_cross_view_does_not_promote_provisional_or_conflicted_candidates():
    from scratch.m4.building.handoff import merge
    job = dict(core=49, ref='C49', official=None, faces=100, gate='reject:low',
               review=['unassigned'], role='building_review', automatic_edit=False)
    link = dict(code='C49', building=None, gate='reject:low', faces=100,
                flags=['glue_suspect'], track_views=75, split_with=['C50'],review_with=['C50'],
                review=True, multibox_views=0)
    decision = merge(job,link)
    assert decision['review']==['unassigned','glue_suspect']
    assert not decision['automatic_edit'] and decision['official'] is None
    with pytest.raises(ValueError):
        merge(job,dict(link,code='C48'))
    with pytest.raises(ValueError):
        merge(job,dict(link,building=49))


@pytest.mark.parametrize('multibox,related', [(3, []), (0, ['C43']), (0, [])])
def test_track_review_survives_without_flags(multibox, related):
    from scratch.m4.building.handoff import merge
    job = dict(ref='C49', official=None, faces=100, gate='reject:low',
               review=['unassigned'], automatic_edit=False)
    link = dict(code='C49', building=None, gate='reject:low', faces=100,
                flags=[], track_views=75, split_with=[], review_with=related,
                review=bool(multibox or related), multibox_views=multibox)
    result = merge(job,link)
    assert result['track_review'] is link['review']
    assert result['multibox_views']==multibox and result['review_with']==related
    assert result['review']==['unassigned']+(['multibox_views'] if multibox else [])
    assert result['automatic_edit'] is False
    with pytest.raises(ValueError):
        merge(job,dict(link,review=not link['review']))


def test_incomplete_or_nonisomorphic_controls_are_not_physical_effects():
    from scratch.m4.building.handoff import delta
    def row(seed,change):
        ref=dict(pl_db=110.,los=False,outage=False)
        return dict(seed=seed,baseline=ref,split=dict(ref),glass_C49=dict(ref,pl_db=110+change),
                    replay={'consistent':True}, baseline_to_split={'same_source_paths':True},
                    split_to_glass_C49={'same_source_paths':False})
    rows=[row(1,-5),row(2,-7)]
    assert delta(rows,'C49',[1,2])==-6
    for comparison in ({'same_source_paths':False}, {}, {'same_source_paths':1}):
        with pytest.raises(ValueError):
            delta([dict(rows[0],baseline_to_split=comparison),rows[1]],'C49',[1,2])
    with pytest.raises(ValueError):
        delta([dict(rows[0],glass_C49=dict(rows[0]['glass_C49'],los=True)),rows[1]],'C49',[1,2])
    with pytest.raises(ValueError):
        delta(rows,'C49',[1,3])
    unstable = row(1,-5)
    for case in ('baseline','split','glass_C49'):
        unstable[case]['los'] = True
    with pytest.raises(ValueError):
        delta([unstable,rows[1]],'C49',[1,2])
    rows[0]['split']['pl_db']=109.
    with pytest.raises(ValueError):
        delta(rows,'C49',[1,2])
    rows[0]['split']['pl_db']=110.
    rows[0]['glass_C49']['outage']=True
    with pytest.raises(ValueError):
        delta(rows,'C49',[1,2])


def _code(module):
    return digest(Path(module.__file__))


def _batch(folder, cfg, trials):
    folder.mkdir(exist_ok=True)
    publish(folder/'binding.json', cfg)
    binding = digest(folder/'binding.json')
    receipts = []
    for case in cfg['cases']:
        for seed in cfg['seeds']:
            file = folder/f'{case}_{seed}.json'
            rows = [link[seed][case] for link in trials]
            publish(file, dict(key=case, binding=binding, seed=seed, rows=rows))
            receipt = dict(file=file.name, binding=binding, sha256=digest(file))
            publish(file.with_suffix('.receipt'), receipt)
            receipts.append(receipt)
    publish(folder/'complete.json', dict(binding=binding, receipts=receipts))
    return receipts


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    # Run the real handoff with eight triangles, two anchors, both batches, no RT solver.
    from scratch.m3.rf import layers

    root, p0, queue, tracks, radio = [tmp_path/k for k in ('root','p0','queue','tracks','radio')]
    for folder in (root/'product',root/'bodies2',root/'rf2/meshes',p0,queue,tracks):
        folder.mkdir(parents=True)
    monkeypatch.setattr(obj, 'ANCHORS', {'C49':(3.2,480,None,[0,1]), 'C43':(4.9,205,32,[2,3])})
    core = np.array([49,49,43,43,0,0,0,0])
    vehicles = np.array([0,0,0,0,0,1,2,3])
    np.savez(root/'bodies2/cores.npz', candidate=core)
    np.savez(root/'product/faces.npz', vehicle_candidate_id=vehicles, rf_layer=(vehicles>0).astype(int))
    rf = root/'rf2'
    vertices = np.array([[0,0,0],[1,0,0],[0,1,0]],'f')
    mat = {k:dict(itu=k,thickness_m=0.35) for k in ('concrete','glass')}
    reg = {k: layers.publish(rf,k,vertices,np.tile([0,1,2],(len(ids),1)),ids)
           for k,ids in [('facade',np.arange(5)),('vehicle',np.arange(5,8))]}
    plan = {k:dict(layer=k, material='concrete') for k in reg}
    base = layers.write_xml(rf/'baseline.xml',reg,mat,plan)
    binding = dict(frame_index='train', manifest='mesh')
    scene = dict(binding=binding, matrix=[], frame='local', mesh_digest='mesh', owner_names=list(reg),
                 registry=reg, scenarios=dict(baseline=base), spec=dict(materials=mat))
    publish(rf/'scene.json',scene)
    source = digest(rf/'scene.json')
    outputs = {'faces.npz':digest(root/'product/faces.npz')}
    product = dict(binding=binding, faces=len(core), source_to_local=[], frame='local',
                   inputs={'rf2/scene.json':source}, rf_layers=list(reg), outputs=outputs)
    publish(root/'product/manifest.json',product)
    product_sha = digest(root/'product/manifest.json')
    split = portable_scene.baseline_plan(product,scene)
    shutil.copytree(rf,radio/'rf2')
    obj.split_scene(radio/'rf2',split,mat,core)
    publish(radio/'rf2/scene.json',split)
    scene_sha = digest(radio/'rf2/scene.json')

    links, rays, trials = [], [], []
    for name,(band, second, building, faces) in obj.ANCHORS.items():
        link = dict(band=band,second=second,tx=[0,0,0],rx=[1,0,0],support=401)
        links.append(link)
        hits = [dict(layer='facade',building=building,face=i) for i in faces]
        rays.append(dict(link,crossings=hits,robust={'glass':-5.}))
        def row(case, seed):
            original = case in ('archive','baseline')
            treatment = case=='glass_'+name
            face = faces[int(treatment)]  # Material changes may change physical paths.
            hit = dict(layer='facade' if original else name, primitive=face if original else int(treatment),
                       face=face, event=4)
            pl = 95. if treatment else 100.
            if case=='archive' and seed==62:
                pl += 1e-12  # Consistent replay, not bitwise identical.
            gain = 10**(-pl/10)
            return dict(link, positive=1, valid=1, los=False, outage=False, pl_db=pl, gain=gain,
                        mean_delay_ns=5.,ds_ns=0.,paths=[dict(gain=gain,delay_ns=5.,hits=[hit])])
        trials.append({s:dict(seed=s,**{k:row(k,s) for k in ['archive',*obj.CASES]})
                       for seeds in obj.BATCHES.values() for s in seeds})
    publish(root/'support.json',dict(inputs={'samples_all.csv':'survey','mesh_manifest.json':'mesh'},
                                     mesh_digest='mesh',links=links))
    support = digest(root/'support.json')
    cfgs = {}
    for batch,seeds in obj.BATCHES.items():
        options = 'solver_dense.json' if batch=='patch_dev' else 'solver_confirm.json'
        params = load_json(Path(solve.__file__).with_name(options))
        cfg = dict(cases=['baseline'],seeds=seeds,parameters=params,links=links,scene=source,
                   phase='M3_development',flights='survey',support=support,keep=8,sionna='test',
                   files=solve.bound_files(rf,scene,['baseline']),code=_code(solve))
        frozen = [{s:dict(baseline=t['archive']) for s,t in group.items()} for group in trials]
        archive = _batch(root/batch,cfg,frozen)
        cfgs[batch] = dict(cfg,cases=obj.CASES,scene=scene_sha,archive=archive,
                           files=solve.bound_files(radio/'rf2',split,obj.CASES),
                           keep=params['max_num_paths_per_src'])
    publish(root/'rays2.json',dict(links=rays,scene=source,summary=dict(mismatches=0),
            inputs=[digest(root/b/'complete.json') for b in obj.BATCHES]))
    ray_sha = digest(root/'rays2.json')
    cores = digest(root/'bodies2/cores.npz')
    jobs = [dict(core=obj.TARGETS[k],ref=k,official=v[2],gate='accepted' if v[2] else 'reject:low',
                 faces=2,review=[],radio_priority=True,automatic_edit=False) for k,v in obj.ANCHORS.items()]
    publish(root/'bodies2/catalog.json',dict(candidates=jobs,sha256=cores,rays=ray_sha,binding=binding))
    catalog = digest(root/'bodies2/catalog.json')
    rt = dict(source=source, rays=ray_sha, support=support, catalog=catalog, phase='object_ablation_development',
              ablation=_code(obj),solver=_code(solve),flights='survey',sionna='test',variant='test',
              mitsuba='test',drjit='test',threads=2)
    receipts = {}
    for batch,cfg in cfgs.items():
        _batch(radio/batch,dict(cfg,**rt),trials)
        receipts[batch] = digest(radio/batch/'complete.json')
    comparisons = [obj.compare_trials(list(group.values())) for group in trials]
    counts = {k:split['registry'][k]['faces'] for k in ('facade','other_facade',*obj.TARGETS)}
    publish(radio/'report.json',dict(binding=rt,scene=scene_sha,receipts=receipts,faces=counts,
            schedules=obj.BATCHES,links=comparisons,total=len(core),consistent_replay=True))
    publish(p0/'complete.json',dict(product=product_sha,code=_code(handoff.surface_contract),outputs={}))
    publish(queue/'crossings.json',dict(rows=handoff.intake.crossings(rays,core,np.zeros_like(core),vehicles)))
    publish(queue/'complete.json',dict(product=product_sha,catalog=catalog,p0=digest(p0/'complete.json'),
            rays=ray_sha,code=_code(handoff.intake),survey_code=_code(handoff.survey),jobs=jobs,fragments=0,
            outputs={'crossings.json':digest(queue/'crossings.json')},radio=list(obj.TARGETS.values())))
    rows = [dict(code=j['ref'],label=1,building=j['official'],faces=2,gate=j['gate'],review_with=[],
                 multibox_views=0) for j in jobs]
    rows.extend(dict(code=code,label=7,faces=1,review_with=related,multibox_views=n) for code,related,n
                in [('V001',[],3),('V002',['V003'],0),('V003',['V002'],0)])
    for r in rows:
        r.update(flags=[],track_views=10,split_with=[],review=bool(r['review_with'] or r['multibox_views']))
    publish(tracks/'pairs.json',[dict(codes=['V002','V003'])])
    track = dict(product=product_sha,outputs=outputs,cores=cores,index='train',catalog=catalog,
                 code=_code(handoff.instance_tracks))
    publish(tracks/'summary.json',dict(binding=track,split='train',mesh_faces=len(core),rows=rows,
                                      files={'pairs.json':digest(tracks/'pairs.json')}))
    return dict(root=root,p0=p0,queue=queue,tracks=tracks,radio=radio,out=tmp_path/'out')


def test_handoff_preserves_vehicle_reviews_and_all_material_controls(evidence):
    handoff.run(**evidence)
    result = load_json(evidence['out']/'review.json')
    for job in result['buildings']:
        effects = job['object_control']
        assert [(e['paired_db'],e['robust']) for e in effects if e['crossed']]==[(-5.,True)]
        assert [(e['paired_db'],e['robust']) for e in effects if not e['crossed']]==[(0.,False)]
    a,b,c = result['vehicles']
    assert a['review']==['multibox_views'] and a['multibox_views']==3
    assert b['review_with']==['V003'] and c['review_with']==['V002']
    assert not b['review'] and not c['review']
    assert all(r['track_review'] and not r['automatic_edit'] for r in (a,b,c))


@pytest.mark.parametrize('fault', ['reduced_batch','omitted_batch','missing_receipt','repeated_link',
                                   'omitted_link','omitted_target','non_integer_seed'])
def test_controls_require_frozen_schedule_and_anchors(evidence, fault):
    path = evidence['radio']/'report.json'
    report = load_json(path)
    if fault=='non_integer_seed':
        report['schedules']['patch_dev'][0] = 42.0
    elif fault=='reduced_batch':
        report['schedules']['patch_confirm'].pop()
        for link in report['links']:
            link['pairs'].pop()
    elif fault=='omitted_batch':
        report['schedules'].pop('patch_confirm')
        for link in report['links']:
            del link['pairs'][3:]
    elif fault=='missing_receipt':
        report['receipts'].pop('patch_dev')
    elif fault=='repeated_link':
        report['links'].append(report['links'][0])
    else:
        # Also shrink the intake so a remaining valid crossing can't hide the omission.
        q = evidence['queue']/'complete.json'
        summary = load_json(q)
        summary['radio'].pop()
        publish(q,summary)
        if fault=='omitted_link':
            report['links'].pop()
    publish(path,report)
    with pytest.raises(ValueError):
        handoff.run(**evidence)
    assert not (evidence['out']/'review.json').exists()


@pytest.mark.parametrize('fault', ['robust','delay','batch','paths','replay','fabricated_effect'])
def test_report_controls_must_be_reproducible_from_raw_rows(evidence, fault):
    path = evidence['radio']/'report.json'
    report = load_json(path)
    link = report['links'][0]
    key = 'split_to_glass_C49'
    if fault=='robust':
        link['pooled'][key]['robust_3db'] = False
    elif fault=='delay':
        link['pairs'][0]['glass_C49']['mean_delay_ns'] += 1
    elif fault=='batch':
        link['by_batch']['patch_dev'][key]['pl_db']['n'] -= 1
    elif fault=='paths':
        link['pairs'][1][key]['same_source_paths'] = True
    elif fault=='replay':
        link['pairs'][-1]['replay']['identical'] = True
    else:
        for pair in link['pairs']:
            pair['glass_C49']['pl_db'] += 1
            pair[key]['pl_db'] += 1
        link['pooled'][key]['pl_db']['paired_median'] += 1
    publish(path,report)
    with pytest.raises(ValueError):
        handoff.run(**evidence)
    assert not (evidence['out']/'review.json').exists()


@pytest.mark.parametrize('fault', ['raw_receipt','archive_file','wrong_source_face','false_primitive',
                                   'truncated','changed_binding','foreign_scene','wrong_batch',
                                   'archive_receipt','changed_assets','foreign_crossing'])
def test_raw_batch_and_frozen_source_cannot_be_substituted(evidence, fault):
    radio,root = evidence['radio'],evidence['root']
    batch = 'patch_confirm'
    folder = radio/batch
    report = load_json(radio/'report.json')
    if fault=='raw_receipt':
        file = folder/'split_62.receipt'
        publish(file,dict(load_json(file),sha256='wrong'))
    elif fault=='archive_file':
        file = root/batch/'baseline_62.json'
        file.write_bytes(file.read_bytes()+b' ')
    elif fault=='foreign_scene':
        report['scene'] = report['binding']['source']
    elif fault=='changed_assets':
        file = radio/'rf2/meshes/other_facade.npy'
        np.save(file,np.array([0]))
    elif fault=='foreign_crossing':
        q = evidence['queue']
        crossings = load_json(q/'crossings.json')
        crossings['rows'].append(dict(crossings['rows'][0],ref='C43'))
        publish(q/'crossings.json',crossings)
        summary = load_json(q/'complete.json')
        summary['outputs']['crossings.json'] = digest(q/'crossings.json')
        publish(q/'complete.json',summary)
    else:
        # Re-sign the raw batch and report receipt; self-consistency is not provenance.
        cfg,data = obj.sensitivity.read(folder)
        trial = data['split'][0][-1]
        if fault=='wrong_source_face':
            trial['paths'][0]['hits'][0].update(primitive=1,face=1)
        elif fault=='false_primitive':
            trial['paths'][0]['hits'][0]['primitive'] = 1
        elif fault=='truncated':
            trial['paths'].clear()
        elif fault=='changed_binding':
            cfg['source'] = 'foreign'
        elif fault=='wrong_batch':
            cfg['parameters'] = load_json(radio/'patch_dev/binding.json')['parameters']
        elif fault=='archive_receipt':
            cfg['archive'][0]['sha256'] = 'foreign'
        trials = [{seed:{case:data[case][j][i] for case in cfg['cases']}
                   for i,seed in enumerate(cfg['seeds'])} for j in range(len(cfg['links']))]
        _batch(folder,cfg,trials)
        report['receipts'][batch] = digest(folder/'complete.json')
    publish(radio/'report.json',report)
    with pytest.raises(ValueError):
        handoff.run(**evidence)
    assert not (evidence['out']/'review.json').exists()
