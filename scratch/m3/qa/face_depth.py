"""Triangle-centre diagnostics on the entire immutable A mesh, never a label vote."""
import argparse
from pathlib import Path

import numpy as np

from scratch.m3.qa import coarse_trace as ct, instance_scene, nearer_surface
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

# Same metre band as tower_support. Counts are diagnostics, not truth labels.
BAND = 1.0
FIELDS = 'inside valid first same tight occluded nearer farther farther_visible'.split()


def zeros(n):
    return dict({k: np.zeros(n, 'u2') for k in FIELDS}, directions=np.zeros(n, 'u1'))


def accumulate(out, ray, points, ids, pose, mat, d, n):
    uv, visible, z = ct.view_support.project(points, mat, pose)
    out['inside'][ids[visible]] += 1
    at, delta = ct.ranges(uv, z, visible, pose[2], d, n)
    if not len(at):
        return
    camera = mat[:3, :3] @ (-pose[0].T @ pose[1]) + mat[:3, 3]
    target = points[at]
    gap, hit = nearer_surface.cast(ray, camera, target)
    ix = ids[at]
    first = (hit == ix) & (np.abs(gap) <= BAND)
    near = delta < -BAND
    far = delta > BAND
    same = first & ~(near | far)
    out['valid'][ix] += 1
    out['first'][ix[first]] += 1
    out['same'][ix[same]] += 1
    out['tight'][ix[same & (np.abs(delta) <= BAND/2) & (np.abs(gap) <= BAND/2)]] += 1
    out['occluded'][ix[near & (gap < -BAND) & (np.abs(delta-gap) <= BAND)]] += 1
    out['nearer'][ix[near]] += 1
    out['farther'][ix[far]] += 1
    out['farther_visible'][ix[first & far]] += 1
    # Direction of the observer. A vertical view must not count as a side.
    vec = camera - target[same]
    axis = np.abs(vec).argmax(1)
    bit = np.where(axis == 2, 4, axis*2 + (vec[np.arange(len(vec)),axis] < 0))
    out['directions'][ix[same]] |= (1 << bit).astype('u1')


def partition(points, step=12.):
    # Sort once. Only cull whole boxes beyond a plane, never a partial box.
    cells = np.floor(points / step).astype('i4')
    cells -= cells.min(0)
    key = np.ravel_multi_index(cells.T, cells.max(0)+1)
    order = np.argsort(key, kind='stable').astype('i4')
    starts = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1]
    xyz = points[order]
    lo, hi = np.minimum.reduceat(xyz, starts), np.maximum.reduceat(xyz, starts)
    return order, starts, np.r_[starts[1:],len(order)], (lo+hi)/2, (hi-lo)/2


def candidates(blocks, mat, pose):
    order, starts, ends, center, half = blocks
    rot, t, k, wh = pose
    fx, fy, cx, cy = k
    planes = np.array([[0,0,1],[fx,0,cx],[-fx,0,wh[0]-cx],
                       [0,fy,cy],[0,-fy,wh[1]-cy]])
    cam = ((center-mat[:3,3]) @ mat[:3,:3]) @ rot.T + t
    maximum = cam @ planes.T + half @ np.abs(mat[:3,:3] @ rot.T @ planes.T)
    ix = np.flatnonzero((maximum >= -1e-7).all(1))
    if not len(ix):
        return order[:0]
    return np.concatenate([order[a:b] for a,b in zip(starts[ix], ends[ix])])


def ply_scene(v, f):
    # PLY's variable-length header can leave the memmap unaligned (=f not f).
    return ct.geometry.scene(np.require(v, dtype=np.float32, requirements=['A','C']), f)


def run(root, ws, inputs, out):
    out.mkdir(exist_ok=False)
    v, f, _, product = instance_scene.load_product(root)
    info = load_json(root/'product/manifest.json')
    manifest = root/'bound/mesh_manifest.json'
    names, poses, mat, records = ct.dc.frozen(ws, inputs, manifest)
    if (info['binding']['manifest'] != digest(manifest)
            or not np.array_equal(info['source_to_local'], mat)
            or len(set(names)) != len(names) or len(names) > 65535):
        raise ValueError('unbound depth projection')
    points = v[f].mean(1, dtype='f8')
    blocks = partition(points)
    ray = ply_scene(v, f)
    obs = zeros(len(f))
    print('bound', product, 'faces', len(f), 'train', len(names), flush=True)
    for j, name in enumerate(names, 1):
        pose = poses[name]
        ids = candidates(blocks, mat, pose)
        d, n = ct.dc.maps(ws, name, pose, records[name])
        for start in range(0, len(ids), 180000):
            ix = ids[start:start+180000]
            accumulate(obs, ray, points[ix], ix, pose, mat, d, n)
        del d, n
        if j % 50 == 0 or j in (1,5,len(names)):
            print('verified train', j, 'of', len(names), flush=True)
    if (any((obs[x] > obs[y]).any() for x,y in (
            ('valid','inside'),('first','valid'),('same','first'),('tight','same'),
            ('occluded','nearer'),('farther_visible','farther')))
            or np.any((obs['same']>0) != (obs['directions']>0))
            or np.any(obs['nearer'].astype(int)+obs['farther']+obs['same'] > obs['valid'])):
        raise ValueError('inconsistent counts')
    path = out/'observations.npz'
    np.savez(path, **obs)
    publish(out/'complete.json', dict(product=product, code=digest(Path(__file__)),
            receipt=digest(ws/'inventory.csv'), train=digest(inputs/'A.csv'),
            faces=len(f), views=len(names), band_m=BAND, sha256=digest(path),
            rays={k:int(obs[k].sum()) for k in FIELDS},
            note='One centroid per face. First is exact triangle ID on a valid-depth ray. '
                 'Directions bits: +X -X +Y -Y vertical (dominant axis). Not independent views.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','ws','inputs','out'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
