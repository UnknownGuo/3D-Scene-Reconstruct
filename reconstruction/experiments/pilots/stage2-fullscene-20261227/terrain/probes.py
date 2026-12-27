"""Repeat fixed roof/eave links and test matched water reflections with Sionna RT."""
import argparse
from pathlib import Path
import json

import numpy as np
from scipy import ndimage
import mitsuba as mi
mi.set_variant('llvm_ad_mono_polarized')
import drjit as dr
dr.set_thread_count(3)
from sionna.rt import load_scene, PathSolver, PlanarArray, Transmitter, Receiver
from rtlinks import test, jsonready


def scenario(rt):
    scene = load_scene(str(rt/'scene.xml'),merge_shapes=False)
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    scene.rx_array = PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    tx = Transmitter('test_tx',[0.,0.,1.])
    rx = Receiver('test_rx',[0.,1.,1.])
    scene.add(tx)
    scene.add(rx)
    return scene,PathSolver(),tx,rx


def water_probe(baseline, candidate, review, water_id):
    with np.load(review,allow_pickle=False) as z:
        wet = z['before']==water_id
        origin = z['bounds'][:2]
    if not wet.any():
        return None
    distance = ndimage.distance_transform_edt(np.pad(wet,1))[1:-1,1:-1]
    j,i = np.unravel_index(distance.argmax(),distance.shape)
    xy = origin + (np.array([i,j],float)+[.35,.68])*.5
    if distance[j,i] < 4:
        return {'status':'unassessed','reason':'no interior four cells from shore'}
    sides = []
    for scene in (baseline[0],candidate[0]):
        match = scene.mi_scene.ray_intersect(mi.Ray3f(mi.Point3f(float(xy[0]),float(xy[1]),1000),mi.Vector3f(0,0,-1)))
        shape = match.shape
        try:
            actual = shape.id()
        except (AttributeError,TypeError):
            actual = shape[0].id()
        if actual != 'mesh-Terrain_water':
            return {'status':'unassessed','reason':'interior target is occluded from above','shape':actual}
        sides.append((np.asarray(match.p).reshape(3).astype(float),int(match.prim_index.numpy()[0])))
    target = sides[0][0]
    if np.linalg.norm(target-sides[1][0])>.001:
        return {'status':'fail','reason':'matched water height changed','targets':[q[0] for q in sides]}
    result = {'target':target,'target_shore_distance_m':float(distance[j,i]*.5)}
    for label,ctx,side in zip(('baseline','candidate'),(baseline,candidate),sides,strict=True):
        q = {'test':'specular','primitive':side[1],'target':target,
             'tx':target+[-1.35,0,2.5],'rx':target+[1.35,0,2.5]}
        result[label] = test(*ctx,'Terrain_water',q,262144,42)
    result['status'] = 'pass' if result['baseline']['pass_physics'] and result['candidate']['pass_physics'] else 'fail'
    return result


def roof_cases(root,site):
    choices = {}
    for folder in ('gpu','fan','probes'):
        path = root/folder/(site+'.json')
        if not path.is_file():
            continue
        source = json.loads(path.read_text())
        for building, checks in source.get('objects',{}).items():
            for row in checks:
                key = (building,row['type'])
                if key in choices or not row['pass_physics']:
                    continue
                good = next((a for a in row['attempts'] if a['results'] and all(x['pass_physics'] for x in a['results'])),None)
                if good:
                    q = good['probe']
                    q = dict(q,**{k:np.asarray(q[k]) for k in ('tx','rx','target')})
                    choices[key] = (q,good['results'][0]['samples'],good['results'][0]['seed'],str(path))
    return choices


def main(source,comparison,review,roster,output):
    md = json.loads((comparison/'manifest.json').read_text())
    original = json.loads((source/'manifest.json').read_text())
    a,b = scenario(source),scenario(comparison)
    rows = []
    old_shapes = {r['id']:r for r in original['objects']}
    new_shapes = {r['id']:r for r in md['objects']}
    for (tag,kind),(probe,samples,seed,path) in roof_cases(roster,md['site']).items():
        if tag not in old_shapes or tag not in new_shapes:
            raise ValueError(('Frozen probe object missing',tag))
        for field in ('xyz_sha256','tri_sha256','face_labels_sha256'):
            if old_shapes[tag][field] != new_shapes[tag][field]:
                raise ValueError(('Frozen probe object changed',tag,field))
        before = test(*a,tag,probe,samples,seed)
        after = test(*b,tag,probe,samples,seed)
        rows.append(dict(object=tag,kind=kind,source=path,baseline=before,candidate=after,
                         regression=bool(before['pass_physics'] and not after['pass_physics'])))
        print(md['site'],tag,kind,before['pass_physics'],after['pass_physics'],flush=True)
    water = water_probe(a,b,review,md['material_names'].index('water'))
    print(md['site'],'water', None if water is None else water['status'],flush=True)
    output.write_text(json.dumps({'site':md['site'],'water':water,'roof':rows,'frequency_hz':3.5e9},
                                 ensure_ascii=False,default=jsonready,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('source','comparison','review','roster','output'):
        cli.add_argument(key,type=Path)
    args=cli.parse_args()
    main(args.source,args.comparison,args.review,args.roster,args.output)
