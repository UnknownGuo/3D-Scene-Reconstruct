"""Read-only candidate work orders, separate from official edit targets."""
import argparse
from pathlib import Path
import numpy as np

from scratch.m3.qa import core_checkpoints, instance_scene, surface_contract as sc
from scratch.m3.qa.gap_sources import checked
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.building import survey


def unseeded(f,nv,mask):
    """Edge-only fragments, not buildings. U number = first source face + 1."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ids = np.flatnonzero(mask)
    result = np.zeros(len(f),'i4')
    if not len(ids):
        return result
    edge = sc.keys(f[ids],nv).ravel()
    order = np.argsort(edge,kind='stable')
    link = np.flatnonzero(np.diff(edge[order])==0)
    ij = (order[link]//3, order[link+1]//3)
    graph = coo_matrix((np.ones(len(link),bool),ij),shape=(len(ids),)*2)
    n,group = connected_components(graph,directed=False)
    start = np.full(n,len(f),int)
    np.minimum.at(start,group,ids)
    result[ids] = start[group]+1
    return result


def identities(core,official,unassigned,lab,quarantine,pending):
    if (set(quarantine)&set(pending) or
            not set(quarantine+pending)<=set(np.unique(core[core>0])) or
            np.any((core>0)&(unassigned>0)) or
            not np.array_equal((core>0)|(unassigned>0),lab==1)):
        raise ValueError('inconsistent identities')
    hold = np.isin(core,quarantine)
    review = np.isin(core,pending)
    if (official[hold]==0).any() or (official[review]>0).any():
        raise ValueError('official/pending mismatch')
    return dict(working_official=np.where(hold,0,official),quarantine=hold,
                provisional_core=np.where(review,core,0),fragment=unassigned,
                class_for_review=np.where(hold,0,lab))


def crossings(links,core,frag,vehicles):
    rows = []
    for link in links:
        for hit in link['crossings']:
            i = hit['face']
            if type(i) is not int or not 0<=i<len(core):
                raise ValueError('foreign crossing')
            ref = (f'C{core[i]:02d}' if core[i] else f'U{frag[i]}' if frag[i]
                   else f'V{vehicles[i]}' if vehicles[i] else None)
            rows.append(dict(ref=ref,face=i,band=link['band'],second=link['second'],
                             complete=link['support']==401, layer=hit['layer'],
                             interventions=sorted(link['robust']),
                             global_glass='glass' in link['robust'] and hit['layer']=='facade'))
    return rows


def reasons(record,trial,building):
    why = [k for k in sc.PARTS[1:] if not record[k]['both_m2']]
    if not building:
        why.append('unassigned')
    if trial!='unchanged':
        why.append(trial)
    if not record['near_ground_edge_faces']:
        why.append('foot')
    if record['passage']['clear']:
        why.append('clearance')
    if record['passage']['missing_terrain']:
        why.append('unresolved_terrain')
    return why


def run(root,audit,surface,out):
    out.mkdir(exist_ok=False)
    v,f,pack,prod = instance_scene.load_product(root)
    mf = load_json(root/'product/manifest.json')
    lab = pack['label_id']
    owner = pack['building_instance_id']
    vehicle = pack['vehicle_candidate_id']
    p0 = load_json(surface/'complete.json')
    trial = load_json(audit/'trial1/trial.json')
    profile = load_json(audit/'body_profiles1/profiles.json')
    catalog = load_json(checked(root/'bodies2/catalog.json',p0['catalog']))
    rays = load_json(checked(root/'rays2.json',catalog['rays']))
    checked(root/'rf2/scene.json',rays['scene'])
    checked(audit/'building_look1/summary.json',trial['measured'])
    checked(audit/'body_profiles1/profiles.json',trial['profile'])
    checked(surface/'ground.npz',p0['outputs']['ground.npz'])
    if (p0['product']!=prod or trial['product']!=prod or profile['product']!=prod or
            p0['code']!=digest(Path(sc.__file__)) or trial['profile']!=p0['inputs']['profiles'] or
            catalog['binding']!=mf['binding'] or rays['summary']['mismatches'] or
            rays['scene']!=mf['inputs']['rf2/scene.json'] or
            [digest(root/k/'complete.json') for k in ('patch_dev','patch_confirm')]!=rays['inputs']):
        raise ValueError('foreign geometry, candidate evidence or radio run')
    with np.load(checked(surface/'faces.npz',p0['outputs']['faces.npz'])) as z:
        core = z['core']
        if not (np.array_equal(z['official'],owner) and np.array_equal(z['source_semantic'],lab)
                and np.array_equal(z['semantic'],pack['evidence_type']) and np.array_equal(z['vehicle'],vehicle)):
            raise ValueError('wrong face source')
    with np.load(checked(root/'bodies2/cores.npz',catalog['sha256'])) as z:
        if not np.array_equal(z['candidate'],core):
            raise ValueError('changed cores')
    core_checkpoints.membership(catalog['candidates'],lab,core,owner)
    fragment = unseeded(f,len(v),(core==0)&(lab==1))
    overlay = identities(core,owner,fragment,lab,trial['flagged'],trial['review'])
    hits = crossings(rays['links'],core,fragment,vehicle)
    radio = [r['core'] for r in survey.order(catalog)]
    ranked = survey.order(catalog,radio=False)
    if len(ranked)!=len(catalog['candidates']):
        raise ValueError('dropped work order')
    raw = {r['core']:r for r in trial['rows']}
    geo = {r['core']:r for r in p0['records']}
    if not (len(raw)==len(geo)==len(ranked)==len(trial['rows'])==len(p0['records'])):
        raise ValueError('incomplete candidate join')
    jobs=[]
    for row in ranked:
        c = row['core']
        a,q = raw[c],geo[c]
        kind = a['trial']
        if (row['building']!=q['building'] or a['official']!=q['building'] or
                (kind=='canopy_conflict') != (c in trial['flagged']) or
                (kind=='building_review') != (c in trial['review']) or
                sum(a['all_faces'])!=row['faces'] or q['all_faces']['faces']!=row['faces']):
            raise ValueError('proposal identity mismatch')
        ref=f'C{c:02d}'
        if (c in radio)!=any(h['global_glass'] and h['complete'] and h['ref']==ref for h in hits):
            raise ValueError('source radio ownership mismatch')
        jobs.append(dict(ref=ref,core=c,official=row['building'],gate=row['gate'],
                         role=kind,review=reasons(q,kind,row['building']),
                         radio_priority=c in radio,automatic_edit=False,faces=row['faces'],
                         photo_faces=a['all_faces'],photo_top=a['upper_top_cells'],top=q['top']))
    jobs.sort(key=lambda j:(not j['radio_priority'],j['role']=='unchanged',j['core']))
    np.savez_compressed(out/'identities.npz',**overlay)
    unique,counts = np.unique(fragment[fragment>0],return_counts=True)
    np.savez_compressed(out/'unseeded.npz',segment=unique,count=counts)
    publish(out/'crossings.json',dict(rows=hits,links=len(rays['links']),
            note='All straight-line crossings including partial traces, not per-object causality.'))
    publish(out/'complete.json',dict(product=prod,code=digest(Path(__file__)),
        survey_code=digest(Path(survey.__file__)),p0=digest(surface/'complete.json'),
        trial=digest(audit/'trial1/trial.json'),catalog=p0['catalog'],rays=catalog['rays'],
        outputs={p.name:digest(p) for p in out.iterdir()}, jobs=jobs,radio=radio,
        provisional=trial['review'],quarantine=trial['flagged'],fragments=len(unique),
        unseeded_faces=int(counts.sum()),radio_links=len(rays['links']),crossings=len(hits),
        provisional_faces=int((overlay['provisional_core']>0).sum()),
        quarantined_faces=int(overlay['quarantine'].sum()),
        note='Never use provisional C or fragment U as official B IDs. Class zero is an '
             'abstention in the review layer only. All jobs are review-only.'))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','audit','surface','out'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
