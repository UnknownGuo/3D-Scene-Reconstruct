"""Derive a light, solid display crown from a downloaded tree's leaf geometry."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes


def topology(faces, n_vertices):
    edges = np.stack((faces, np.roll(faces, 1, axis=1)), axis=2).reshape(-1, 2)
    a, b = np.sort(edges, axis=1).T.astype(np.int64)
    _, count = np.unique(a * n_vertices + b, return_counts=True)
    return dict(open_edges=int((count == 1).sum()), nonmanifold_edges=int((count > 2).sum()))


def build(mesh_path, lock_path, destination, pitch):
    with np.load(mesh_path, allow_pickle=False) as data:
        vertices = data['vertices']
        triangles = data['triangles']
        material_names = data['materials']
        foliage = np.array(['leaves' in name.lower() or 'foliage' in name.lower()
                            for name in material_names])
        if not foliage.any():
            raise ValueError('Expected an explicitly tagged foliage material')
        leaf_vertices = vertices[np.unique(triangles[foliage[data['material']]])]
        source_triangles = len(triangles)
    source = json.loads(lock_path.read_text())
    root = leaf_vertices.min(0) - 3 * pitch
    cells = np.rint((leaf_vertices - root) / pitch).astype(np.int64)
    density = np.zeros(tuple(cells.max(0) + 4), np.float32)
    density[tuple(cells.T)] = 1.
    # A low-pass spatial envelope retains the downloaded branching silhouette.
    field = ndimage.gaussian_filter(density, .85)
    leaf_solid = ndimage.binary_fill_holes(field > .29)
    labels, n = ndimage.label(leaf_solid)
    counts = np.bincount(labels.ravel())
    keep = counts > 9
    keep[0] = False
    field = ndimage.gaussian_filter(keep[labels].astype(np.float32), .64)
    v, f, _, _ = marching_cubes(field, .39, spacing=(pitch,) * 3,
                                allow_degenerate=False)
    if np.einsum('ij,ij->', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) < 0:
        f = f[:, [0, 2, 1]]
    lo, hi = v.min(0), v.max(0)
    origin = (lo + hi) * .5
    origin[2] = lo[2]
    v = v - origin
    quality = topology(f, len(v))
    if any(quality.values()):
        raise ValueError(f'Invalid proxy topology {quality}')
    high = v[f, 2].mean(1)
    palette = np.digitize(high, np.quantile(high, [.22, .48, .73])).astype(np.uint8)
    meta = dict(provider=source['provider'], id=source['id'], page=source['page'],
                license=source['license'], license_url=source['license_url'],
                source_sha256=source['files'][source['entry']]['sha256'],
                source_triangles=source_triangles, triangles=len(f), vertices=len(v),
                preprocessing='volumetric envelope of baked leaf mesh, small components removed',
                geometry='solid foliage component only; original ground-registered trunks retained',
                unit='m', pivot='crown bottom center', up='+Z', isotropic_voxel_m=pitch,
                physical_material='canopy', license_url_source=source['terms_url'],
                source_foliage_vertices=len(leaf_vertices), topology=quality,
                original_leaf_extent_m=np.ptp(leaf_vertices, axis=0).tolist(),
                normalized_extent_m=np.ptp(v, axis=0).tolist())
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, v=v.astype('<f4'), f=f.astype('<i4'),
                        color_index=palette, meta=json.dumps(meta, ensure_ascii=False))
    meta['prototype_sha256'] = hashlib.file_digest(destination.open('rb'), 'sha256').hexdigest()
    destination.with_suffix('.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', type=Path)
    parser.add_argument('lock', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--pitch', default=.20, type=float)
    args = parser.parse_args()
    build(args.mesh, args.lock, args.destination, args.pitch)
