"""Separate missing coverage from unsupported interpolated spans; retain real samples."""
import argparse
from pathlib import Path

import numpy as np

from scratch.m3.qa import face_depth as fd, zone_summary
from scratch.m3.refine import cloud, terrain_grid as tg, geometry
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

GAPS = ('not_missing', 'few_views', 'few_in_range', 'few_depths',
        'foreground_only', 'other_depths', 'column_has_samples')


def classify(mask, top, dep, sight, minimum):
    missing = mask & (top < 0)
    index = sight['index']
    if minimum < 1 or not np.array_equal(index, np.flatnonzero(mask & (dep == 0))):
        raise ValueError('misaligned sightline sample')
    a, b, c, d = (np.asarray(sight[k]) for k in ('inside','in_range','available','nearer'))
    if (any(x.shape != index.shape for x in (a,b,c,d)) or np.any(a < b)
            or np.any(b < c) or np.any(c < d)):
        raise ValueError('inconsistent measurements')
    gap = np.zeros(mask.shape, 'u1')
    gap.ravel()[index] = np.select([a < minimum, b < minimum, c < minimum, c == d],
                                   [1, 2, 3, 4], default=5)
    gap[dep > 0] = 6
    gap[~missing] = 0
    return gap


def extract(points, mat, g, keep):
    rows, positions, flat = [], [], []
    for start in range(0, len(points), 300000):
        xyz = cloud.xyz(points[start:start+300000]) @ mat[:3,:3].T + mat[:3,3]
        y, x, valid = tg.locations(xyz[:,:2], g)
        at = np.flatnonzero(valid & keep[y,x])
        rows.append(start+at)
        positions.append(xyz[at])
        flat.append(y[at]*g['nx']+x[at])
    return tuple(np.concatenate(seq) for seq in (rows, positions, flat))


def support(delta, hit, step):
    hidden = hit < -step
    return (np.abs(delta) <= step) & ~hidden, (delta > step) & ~hidden, hidden


def verify_samples(root, ws, inputs, xyz, step):
    names, poses, mat, records = fd.ct.dc.frozen(ws, inputs, root/'bound/mesh_manifest.json')
    if len(names) > np.iinfo(np.uint16).max or len(set(names)) != len(names):
        raise ValueError('duplicate frames or too many frames for uint16 counts')
    counts = {k:np.zeros(len(xyz), 'u2') for k in ['agree','through','hidden','valid']}
    if not len(xyz):
        return counts
    v, f, _, _ = fd.instance_scene.load_product(root)
    ray = fd.ply_scene(v,f)
    blocks = fd.partition(xyz)
    for j, name in enumerate(names,1):
        pose = poses[name]
        ids = fd.candidates(blocks,mat,pose)
        if not len(ids):
            continue
        uv, ok, z = fd.ct.view_support.project(xyz[ids],mat,pose)
        if not ok.any():
            continue
        d,n = fd.ct.dc.maps(ws,name,pose,records[name])
        at,delta = fd.ct.ranges(uv,z,ok,pose[2],d,n)
        if not len(at):
            continue
        ix = ids[at]
        camera = mat[:3,:3] @ (-pose[0].T @ pose[1]) + mat[:3,3]
        gap,_ = fd.nearer_surface.cast(ray,camera,xyz[ix])
        counts['valid'][ix] += 1
        for key,mask in zip(('agree','through','hidden'), support(delta,gap,step)):
            counts[key][ix[mask]] += 1
        if j%200 == 0:
            print('train',j,flush=True)
    return counts


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError('changed input: '+path.name)
    return path


def run(root, ws, inputs, coverage, audit, out):
    out.mkdir(exist_ok=False)
    mf,g,t,reg,_,ev = zone_summary.verify(root,coverage)
    prod = digest(root/'product/manifest.json')
    col, empty, near = (audit/k for k in ('depth_v1','empty_v1','nearest3d'))
    src = root.parent/'surface.json'
    meta,dc,ec,dist = map(load_json,[src,col/'columns.json',empty/'empty.json',near/'distances.json'])
    bind = dc['binding']
    checked(col/'columns.json',ec['columns'])
    checked(ws/'inventory.json',bind['inventory'])
    checked(ws/'train_workspace.json',bind['workspace'])
    checked(coverage/'coverage_summary.json',bind['extent'])
    if (dc['grid'] != g or dc['matrix'] != mf['source_to_local'] or meta['matrix'] != dc['matrix']
            or bind['coverage'] != mf['coverage'] or bind['origin'] != meta['hashes']['L1_mesh_manifest.json']
            or dist['bindings'] != dict(coverage=mf['coverage'],mesh=mf['binding']['manifest'],
                    survey=digest(root/'terrain/survey.json'),surface=digest(src))):
        raise ValueError('misaligned depth, grid or source cloud')
    with np.load(checked(col/'frames.npz',dc['sha256'])) as z:
        dep = z['count']
    mask = (reg & 1)>0
    minimum = ec['config']['required_views']
    with np.load(checked(empty/'sight.npz',ec['sha256'])) as z:
        gap = classify(mask,t['face'],dep,z,minimum)
    distance = np.load(checked(near/'distances.npy',dist['sha256']))
    surface = mask & (t['face'] >= 0)
    if not np.isfinite(distance[surface]).all():
        raise ValueError('unmeasured top hits')
    weak = surface & (distance > 4*g['step'])
    samples = cloud.read_cloud(checked(root.parent/'surface.ply',meta['sha256']))
    ix,xyz,flat = extract(samples,np.asarray(meta['matrix']),g,(gap>0)|weak)
    print('source points',len(ix),'cells',len(np.unique(flat)),flush=True)
    stats = verify_samples(root,ws,inputs,xyz,g['step'])
    pick = (stats['agree']>=minimum) & (stats['through']==0)
    np.savez_compressed(out/'sample_bank.npz', source_id=ix,xyz=xyz,flat=flat,propose=pick,**stats)
    np.savez_compressed(out/'cells.npz',region=reg,missing_reason=gap,depth_frames=dep,
            weak_top=weak,unknown=surface & (ev==0),distance_m=distance)
    records = {}
    for name,area in [('gap',gap>0),('weak_top',weak)]:
        at = area.ravel()[flat]
        records[name] = dict(cells=int(area.sum()),points=int(at.sum()),
                cells_with_points=len(np.unique(flat[at])),selected=int((at & pick).sum()),
                cells_selected=len(np.unique(flat[at & pick])))
    publish(out/'complete.json',dict(code=digest(Path(__file__)),product=prod,
            inputs={str(x.relative_to(audit)):digest(x) for x in
                (empty/'empty.json',col/'columns.json',near/'distances.json')},
            outputs={p.name:digest(p) for p in out.glob('*.npz')},
            source=meta['sha256'],grid=g,views=minimum,samples=records,
            missing_m2={k:float((gap==i).sum()*g['step']**2) for i,k in enumerate(GAPS) if i},
            note='Missing columns: nominal-plane foreground is not proven occlusion. '
                 'Only actual retained points, not a fill. A sample can be below another surface. '
                 'Selection uses training depth within one grid step, no earlier mesh beyond that band '
                 'on supporting rays and no unoccluded measured rays through it. No new truth.'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','ws','inputs','coverage','audit','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
