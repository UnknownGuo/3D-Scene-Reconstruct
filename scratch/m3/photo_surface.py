"""True-orthographic samples using topmost COLMAP intersections and visible train images."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def scene_of(v, f):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(np.ascontiguousarray(v, np.float32), np.ascontiguousarray(f, np.uint32))
    return scene


def top(scene, bounds, step, above):
    xmin, ymin, xmax, ymax = bounds
    xx = np.arange(xmin+step/2, xmax, step)
    yy = np.arange(ymax-step/2, ymin, -step)
    rays = np.zeros((len(yy), len(xx), 6), np.float32)
    rays[..., 0] = xx
    rays[..., 1] = yy[:, None]
    rays[..., 2] = above
    rays[..., 5] = -1
    out = scene.cast_rays(rays, nthreads=4)
    pos = rays[..., :3].copy()
    pos[..., 2] -= out['t_hit'].numpy()
    face = out['primitive_ids'].numpy().astype(np.int64)
    face[~np.isfinite(pos[..., 2])] = -1
    return pos, face, out['primitive_normals'].numpy()


def cameras(frames, poses, split='train'):
    from gate3_vote import camera_of
    used = set()
    for r in frames:
        gi = int(r['global_index'])
        if (r['split'] != split or {0: 'test', 5: 'val'}.get(gi % 10, 'train') != split
                or gi in used or r['relative_path'] != r['flight']+'/'+r['filename']):
            raise ValueError('invalid or duplicate image')
        used.add(gi)
        e = poses['frames'][r['filename']]
        k, dist, wh = camera_of(e, poses)
        mat = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0., 0., 1.]])
        yield (gi, r['relative_path'], np.array(e['C']), np.array(e['R_wc']), mat, dist, np.array(wh))


def project(xyz, cam):
    _, _, c, r, mat, d, wh = cam
    xc = (xyz-c) @ r.T
    # Reject out-of-frustum rays before applying a radial distortion polynomial.
    good = (xc[:, 2] > 0) & np.all(np.abs(xc[:, :2]) < xc[:, 2:]*wh/np.diag(mat)[:2]*.60, axis=1)
    uv = np.full((len(xyz), 2), -1.)
    if np.any(good):
        uv[good] = cv2.projectPoints(xc[good], np.zeros(3), np.zeros(3), mat, d)[0][:, 0]
    good &= np.all((uv >= 1) & (uv < wh-1), axis=1)
    return uv, good


def photo_colors(scene, xyz, normals, cams, root, max_views=32, down=2):
    """Store the source image per sample. Black/negative IDs mean no visible source."""
    rank = []
    probe = xyz[::max(1, len(xyz)//1024)]
    for cam in cams:
        uv, mask = project(probe, cam)
        if not np.any(mask):
            continue
        q = np.linalg.norm((probe[mask]-cam[2]), axis=1)
        rank.append((float(np.sum(1/q**2)), cam))
    colors = np.zeros((len(xyz), 3), np.uint8)
    gi = np.full(len(xyz), -1, np.int32)
    quality = np.zeros(len(xyz))
    for _, cam in sorted(rank, reverse=True)[:max_views]:
        uv, good = project(xyz, cam)
        ids = np.flatnonzero(good)
        vec = cam[2]-xyz[ids]
        d = np.linalg.norm(vec, axis=1)
        incidence = np.abs(np.sum(normals[ids]*vec, axis=1))/d
        score = incidence**2 / d * (1-.4*np.linalg.norm(uv[ids]/cam[-1]-.5, axis=1))
        can = (score > quality[ids]) & (incidence > .15)
        if not can.any():
            continue
        ids, score, vec = ids[can], score[can], vec[can]
        rays = np.column_stack([xyz[ids], vec]).astype(np.float32)
        hit = scene.test_occlusions(rays, tnear=1.e-4, tfar=.99999, nthreads=4).numpy()
        ids, score = ids[~hit], score[~hit]
        if not len(ids):
            continue
        path = root / cam[1]
        flags = {1:cv2.IMREAD_COLOR, 2:cv2.IMREAD_REDUCED_COLOR_2, 4:cv2.IMREAD_REDUCED_COLOR_4}
        image = cv2.imread(str(path), flags[down] | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None or np.max(np.abs(np.array(image.shape[1::-1])*down-cam[-1])) >= down:
            raise ValueError(f'image unavailable or shape mismatch: {cam[0]}')
        pix = np.floor(uv[ids]/down).astype(int)
        colors[ids] = image[pix[:,1], pix[:,0]]
        quality[ids], gi[ids] = score, cam[0]
    return colors, gi


def ortho(v, f, bbox, step, cams, root, out, limit):
    scene = scene_of(v, f)
    xyz, face, n = top(scene, bbox, step, float(v[:,2].max())+1.)
    valid = face >= 0
    rgb = np.zeros_like(xyz, dtype=np.uint8)
    gi = np.full_like(face, -1, dtype=np.int32)
    rgb[valid], gi[valid] = photo_colors(scene, xyz[valid], n[valid], cams, root, limit)
    out.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out/'ortho.png'), rgb):
        raise OSError(out)
    np.savez_compressed(out/'samples.npz', xyz=xyz, face=face, image=gi, bbox=bbox, step=step)
    info = dict(frame='local metric', xyxy=bbox, resolution_m=step, rows=face.shape[0],
                cols=face.shape[1], mesh_pixels=int(valid.sum()), visible_pixels=int((gi>=0).sum()),
                train_frames=np.unique(gi[gi>=0]).tolist())
    (out/'ortho.json').write_text(json.dumps(info, indent=2)+'\n')
    print(info)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest', type=Path)
    ap.add_argument('frames', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--xyxy', type=float, nargs=4, required=True)
    ap.add_argument('--step', type=float, default=.15)
    ap.add_argument('--limit', type=int, default=32)
    args = ap.parse_args()
    import building_instances as b
    v, f, *_ = b.load_mesh_entry(args.manifest, 'A')
    pose = json.loads((Path(b.GATE)/'gate3/poses_local.json').read_text())['A']
    with args.frames.open() as stream:
        cams = list(cameras(csv.DictReader(stream), pose))
    ortho(v, f, args.xyxy, args.step, cams, Path(b.PROJECT['photo_root']), args.out, args.limit)
