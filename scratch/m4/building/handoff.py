"""Assemble the review-only M4 entrance from bound measurements, not guessed IDs."""
import argparse
import json
from pathlib import Path
import numpy as np

from scratch.m3.qa import instance_tracks, portable_replay, portable_scene, surface_contract
from scratch.m3.qa.gap_sources import checked
from scratch.m3.rf import object_ablation, sensitivity, solve
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.building import intake, survey


def _track_fields(link, reasons=()):
    multibox = link['multibox_views']
    if (type(multibox) is not int or multibox < 0 or
            link['review'] is not bool(link['flags'] or link['review_with'] or multibox)):
        raise ValueError('inconsistent track review')
    review = [*reasons, *link['flags']]
    if multibox:
        review.append('multibox_views')
    return dict(review=review, track_review=link['review'], multibox_views=multibox,
                track_views=link['track_views'], split_with=link['split_with'],
                review_with=link['review_with'])


def merge(job, link):
    if (link['code']!=job['ref'] or link['building']!=job['official'] or
            link['faces']!=job['faces'] or link['gate']!=job['gate'] or job['automatic_edit'] is not False):
        raise ValueError('unbound work order')
    return dict(job, **_track_fields(link, job['review']))


def delta(rows,code,seeds):
    if (not seeds or len(set(seeds))!=len(seeds) or
            sorted(x['seed'] for x in rows)!=sorted(seeds)):
        raise ValueError('incomplete seeds')
    values=[]
    los = rows[0]['split']['los']
    for r in rows:
        before,after=r['split'],r['glass_'+code]
        if (r['replay']['consistent'] is not True or r['baseline']!=before or
                r.get('baseline_to_split',{}).get('same_source_paths') is not True or
                before['outage'] is not False or after['outage'] is not False or
                type(los) is not bool or before['los'] is not los or after['los'] is not los):
            raise ValueError('replay, split, outage or LOS change requires separate analysis')
        values.append(after['pl_db']-before['pl_db'])
    if not np.isfinite(values).all():
        raise ValueError('nonfinite power')
    return float(np.median(values))


def _canonical(value):
    # Compare decoded report data by value AND type (e.g. True != 1), ignoring key order.
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _radio_assets(root, radio, report, product, source, facade, core):
    """Bind the split primitives to the frozen baseline, not report-supplied face IDs."""
    rf = radio/'rf2'
    scene = load_json(checked(rf/'scene.json', report['scene']))
    original = portable_scene.baseline_plan(product, source)
    reg, cases = scene['registry'], scene['scenarios']
    base = original['scenarios']['baseline']
    groups = ('other_facade', *object_ablation.TARGETS)
    if (any(scene[k] != original[k] for k in ('source_manifest','frame','owner_names')) or
            set(cases) != set(object_ablation.CASES) or cases['baseline'] != base or
            set(reg) != set(original['registry']).union(groups) or
            any(reg[k] != v for k,v in original['registry'].items()) or
            report['faces'] != {k:reg[k]['faces'] for k in ('facade',*groups)}):
        raise ValueError('wrong radio scene or facade counts')
    for case in object_ablation.CASES[1:]:
        plan = {k:v for k,v in base['objects'].items() if k!='facade'}
        for k in groups:
            plan[k] = dict(layer=k, material='glass' if case=='glass_'+k else 'concrete')
        materials = {'slot_'+k:dict(source['spec']['materials'][v['material']],key=v['material'])
                     for k,v in plan.items()}
        if (cases[case]['objects'] != plan or cases[case]['materials'] != materials or
                cases[case]['faces'] != base['faces'] or cases[case]['path'] != case+'.xml'):
            raise ValueError('wrong material intervention: '+case)
    original_files = solve.bound_files(root/'rf2', original, ['baseline'])
    files = solve.bound_files(rf, scene, object_ablation.CASES)
    ids = {k:np.load(rf/v['indices'],mmap_mode='r') for k,v in reg.items()}
    if not np.array_equal(ids['facade'], np.flatnonzero(facade)):
        raise ValueError('wrong source facade')
    for k,take in object_ablation.partition(ids['facade'], core).items():
        if reg[k]['faces'] != len(take) or not np.array_equal(ids[k],ids['facade'][take]):
            raise ValueError('wrong ablated faces: '+k)
    # A real primitive in the wrong scenario is also an invalid interaction.
    mappings = {k:{obj['layer']:ids[obj['layer']] for obj in v['objects'].values()}
                for k,v in cases.items()}
    return original_files, files, mappings


def _read_batch(root, radio, report, batch, links, selected, original_files, files):
    """Match the new binding to the archived run, including each baseline receipt."""
    rt = report['binding']
    seeds = object_ablation.BATCHES[batch]
    checked(radio/batch/'complete.json',report['receipts'][batch])
    old, archive = sensitivity.read(root/batch)
    cfg, data = sensitivity.read(radio/batch)
    options = 'solver_dense.json' if batch=='patch_dev' else 'solver_confirm.json'
    params = load_json(Path(solve.__file__).with_name(options))
    receipts = [load_json(root/batch/f'baseline_{seed}.receipt') for seed in seeds]
    expected = dict(rt,archive=receipts,scene=report['scene'],code=rt['solver'],files=files,
                    cases=object_ablation.CASES,links=selected,seeds=seeds,parameters=params,
                    keep=params['max_num_paths_per_src'])
    if (_canonical(cfg) != _canonical(expected) or old['phase'] != 'M3_development' or
            old['scene'] != rt['source'] or
            old['seeds'] != seeds or old['parameters'] != params or old['links'] != links or
            old['code'] != rt['solver'] or 'baseline' not in archive or
            any(old[k] != rt[k] for k in ('flights','support','sionna')) or
            any(old['files'].get(k) != sha for k,sha in original_files.items())):
        raise ValueError('foreign or mispaired RF batch: '+batch)
    return data, archive['baseline'], old['keep']


def _verified_links(root, radio, report, product, catalog, facade, core, hits):
    """Rebuild every pair and contrast from the two receipt chains, without running RT."""
    rt = report['binding']
    source = load_json(checked(root/'rf2/scene.json', rt['source']))
    rays = load_json(checked(root/'rays2.json', rt['rays']))
    support = load_json(checked(root/'support.json', rt['support']))
    if (rt['phase'] != 'object_ablation_development' or catalog['rays'] != rt['rays'] or
            rt['flights'] != support['inputs']['samples_all.csv'] or
            source['mesh_digest'] != support['mesh_digest'] or
            source['binding']['manifest'] != support['inputs']['mesh_manifest.json'] or
            rays['scene'] != rt['source'] or rays['summary']['mismatches'] or
            rays['inputs'] != [digest(root/b/'complete.json') for b in object_ablation.BATCHES]):
        raise ValueError('foreign RF source or archive')
    original_files, files, mappings = _radio_assets(root,radio,report,product,source,facade,core)
    links = [{k:r[k] for k in portable_replay.KEYS} for r in support['links']]
    picks = object_ablation.anchors(links, rays['links'], mappings['split'])
    selected = [links[i] for i in picks]
    for i,code in zip(picks,object_ablation.ANCHORS,strict=True):
        ray = rays['links'][i]
        crossed = [(h['ref'],h['face']) for h in hits if h['global_glass'] and h['complete']
                   and (h['band'],h['second']) == (ray['band'],ray['second'])]
        if 'glass' not in ray['robust'] or crossed != [(code,h['face']) for h in ray['crossings']]:
            raise ValueError('wrong direct crossing: '+code)

    trials = [[] for _ in picks]
    for batch,seeds in object_ablation.BATCHES.items():
        data, archive, keep = _read_batch(root,radio,report,batch,links,selected,original_files,files)
        for j,i in enumerate(picks):
            for n,seed in enumerate(seeds):
                rows = {key:data[key][j][n] for key in object_ablation.CASES}
                rows['archive'] = archive[i][n]
                for key,row in rows.items():
                    frozen = key=='archive'
                    portable_replay.associate(links[i],row,mappings['baseline' if frozen else key])
                    count = min(keep,row['positive']) if frozen else row['positive']
                    if (row['outage'] or row['los'] != rows['archive']['los'] or
                            len(row['paths']) != count or not count or
                            not np.isfinite([row[k] for k in object_ablation.METRICS]).all()):
                        raise ValueError(f'incomplete trace, outage or LOS change: {batch}/{seed}/{key}')
                trials[j].append(dict(seed=seed,**rows))
    # compare_trials checks archive replay with its numerical tolerance and top-K;
    # baseline vs split must additionally have identical full source paths in delta().
    rebuilt = [object_ablation.compare_trials(group) for group in trials]
    if _canonical(rebuilt) != _canonical(report['links']):
        raise ValueError('RF pairs or statistics differ from raw batches')
    return rebuilt


def run(root,p0,queue,tracks,radio,out):
    out.mkdir(exist_ok=False)
    summary = load_json(queue/'complete.json')
    surface = load_json(checked(p0/'complete.json',summary['p0']))
    track = load_json(tracks/'summary.json')
    report = load_json(radio/'report.json')
    catalog = load_json(checked(root/'bodies2/catalog.json',summary['catalog']))
    product = load_json(checked(root/'product/manifest.json',summary['product']))
    binding,rt=track['binding'],report['binding']
    if (summary['product']!=surface['product'] or summary['product']!=binding['product'] or
            product['outputs']!=binding['outputs'] or binding['index']!=product['binding']['frame_index'] or
            summary['catalog']!=binding['catalog'] or summary['catalog']!=rt['catalog'] or
            binding['cores']!=catalog['sha256'] or rt['rays']!=summary['rays'] or
            rt['source']!=product['inputs']['rf2/scene.json'] or
            report['consistent_replay'] is not True or track['split']!='train' or
            report['total']!=product['faces'] or track['mesh_faces']!=product['faces']):
        raise ValueError('cross-run data')
    for module,key in [(intake,summary['code']),(survey,summary['survey_code']),
                       (surface_contract,surface['code']),(instance_tracks,binding['code']),
                       (object_ablation,rt['ablation']),(solve,rt['solver'])]:
        checked(Path(module.__file__),key)
    for folder,mapping in [(p0,surface['outputs']),(queue,summary['outputs']),(tracks,track['files'])]:
        for key,sha in mapping.items():
            checked(folder/key,sha)
    if (_canonical(report['schedules']) != _canonical(object_ablation.BATCHES) or
            set(report['receipts']) != set(object_ablation.BATCHES) or
            [(r['band'],r['second']) for r in report['links']] !=
            [anchor[:2] for anchor in object_ablation.ANCHORS.values()] or
            sorted(summary['radio']) != sorted(object_ablation.TARGETS.values())):
        raise ValueError('wrong ablation schedule, anchors or targets')
    with np.load(checked(root/'product/faces.npz',product['outputs']['faces.npz'])) as z:
        vehicle = z['vehicle_candidate_id']
        facade = z['rf_layer']==product['rf_layers'].index('facade')
    with np.load(checked(root/'bodies2/cores.npz',binding['cores'])) as z:
        core = z['candidate']
    refs = {x['code']:x for x in track['rows']}
    vehicles=[]
    for i,n in enumerate(np.bincount(vehicle)[1:],1):
        row = refs[f'V{i:03d}']
        if not n or row['faces']!=n or row['label']!=7:
            raise ValueError('wrong vehicle identity')
        vehicles.append(dict(ref=row['code'],faces=int(n),automatic_edit=False,
                             **_track_fields(row)))
    jobs = [merge(x,refs[x['ref']]) for x in summary['jobs']]
    index={j['ref']:j for j in jobs+vehicles}
    if set(index)!=set(refs) or len(index)!=len(track['rows']) or len(jobs)!=len(catalog['candidates']):
        raise ValueError('incomplete tracks')
    pairs=load_json(tracks/'pairs.json')
    for pair in pairs:
        a,b=pair['codes']
        if a==b or b not in index[a]['review_with'] or a not in index[b]['review_with']:
            raise ValueError('asymmetric review pair')
    hits=load_json(queue/'crossings.json')['rows']
    links=_verified_links(root,radio,report,product,catalog,facade,core,hits)
    seeds=[s for group in object_ablation.BATCHES.values() for s in group]
    for cid in summary['radio']:
        code=f'C{cid:02d}'
        effects=[]
        for r in links:
            med=delta(r['pairs'],code,seeds)
            stats=r['pooled']['split_to_glass_'+code]
            if not np.isclose(med,stats['pl_db']['paired_median'],atol=1e-9,rtol=0):
                raise ValueError('unreproducible object comparison')
            on_path=any(h['ref']==code and h['global_glass'] and h['complete'] and
                        (h['band'],h['second'])==(r['band'],r['second']) for h in hits)
            effects.append(dict(band=r['band'],second=r['second'],crossed=on_path,
                                paired_db=med,robust=stats['robust_3db']))
        if not any(e['crossed'] for e in effects):
            raise ValueError('no direct crossing control')
        index[code]['object_control']=effects
    publish(out/'review.json',dict(product=summary['product'],code=digest(Path(__file__)),
            sources=dict(p0=summary['p0'],intake=digest(queue/'complete.json'),
                         tracks=digest(tracks/'summary.json'),radio=digest(radio/'report.json')),
            buildings=jobs,vehicles=vehicles,unseeded=summary['fragments'],pair_count=len(pairs),
            note='Review only. No split or union from boxes alone; RF sensitivity is not material truth.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','p0','queue','tracks','radio','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
