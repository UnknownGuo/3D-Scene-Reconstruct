"""Compare frozen V4 equipment anchors with two versions of their host.

Only uses existing release geometry. Topmost and nearest upward surfaces are
screening proxies: no visibility, surface identity, or collision judgment.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from exchange import read


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upward_heights(vertices, faces, x, y):
    p, q, r = vertices[faces].transpose(1, 0, 2)
    u = q - p
    v = r - p
    normal_z = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    upward = normal_z > 1e-10
    p, u, v, normal_z = (a[upward] for a in (p, u, v, normal_z))
    mx, my = x - p[:, 0], y - p[:, 1]
    s = (mx * v[:, 1] - my * v[:, 0]) / normal_z
    t = (u[:, 0] * my - u[:, 1] * mx) / normal_z
    inside = (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)
    return p[inside, 2] + s[inside] * u[inside, 2] + t[inside] * v[inside, 2]


def offsets(mesh, feet):
    results = []
    for x, y, z in feet:
        heights = upward_heights(*mesh, x, y)
        if len(heights) == 0:
            results.append(None)
            continue
        dz = z - heights
        results.append({
            'anchor_minus_top_m': float(z - heights.max()),
            'anchor_minus_nearest_m': float(dz[np.abs(dz).argmin()]),
        })
    return results


def aggregate(groups, key):
    tests = {'total': len(groups), 'missing_surface': 0, 'top_gt_05m': 0,
             'top_gt_10m': 0, 'nearest_gt_05m': 0, 'nearest_gt_10m': 0}
    for entry in groups:
        points = entry[key]
        tests['missing_surface'] += any(point is None for point in points)
        for name in ('top', 'nearest'):
            found = [abs(point[f'anchor_minus_{name}_m'])
                     for point in points if point is not None]
            if found:
                tests[f'{name}_gt_05m'] += max(found) > .05
                tests[f'{name}_gt_10m'] += max(found) > .10
    return tests


def main(v4, p12, output):
    receipt_path = p12 / 'revision2/takeover_r5/evidence/stage2_receipt.json'
    stage2 = json.loads(receipt_path.read_text())
    hosts = []
    groups = []
    for assembly in sorted((v4 / 'delivery/envelope').glob('*/*/assembly.json')):
        site, oid = assembly.parts[-3:-1]
        listing = stage2['sites'][site]
        promoted = oid in listing['planes']
        carried = oid in listing['carried']
        assert promoted != carried, (site, oid)
        phase2 = 'promoted' if promoted else 'carried_stage1'
        variant = 'lod22' if promoted else 'base'
        new_path = p12 / f'buildings/final4h/{variant}/{site}/{oid}.npz'
        digest = sha(new_path)
        if promoted:
            assert digest == listing['planes'][oid]['source_sha'], (site, oid)
        release = json.loads(assembly.read_text())
        hosts.append({'site': site, 'building': oid, 'stage2': phase2,
                      'host_input': str(new_path), 'host_sha256': digest,
                      'assembly_sha256': sha(assembly)})
        relevant = [obj for obj in release['objects'] if obj.get('active') and obj.get('contacts')]
        if not relevant:
            continue
        new = read(new_path, coded=True)
        transform = new['transform']
        current = (new['v'] @ transform[:3, :3].T + transform[:3, 3], new['f'])
        with np.load(assembly.with_name('geometry.npz'), allow_pickle=False) as old:
            control = old['v'], old['f']
        for obj in relevant:
            feet = np.array(obj['contacts'], dtype=float)[:, 0]
            groups.append({
                'site': site, 'building': oid, 'group': obj['id'],
                'kind': obj['kind'], 'stage2': phase2, 'v4_deck': bool(release['deck']),
                'old': offsets(control, feet), 'new': offsets(current, feet),
            })
    data = {
        'stage2_receipt': str(receipt_path), 'stage2_receipt_sha256': sha(receipt_path),
        'host_count': len(hosts), 'host_status': Counter(h['stage2'] for h in hosts),
        'group_count': len(groups), 'anchor_count': sum(len(g['new']) for g in groups),
        'old_control': aggregate(groups, 'old'), 'new_transfer': aggregate(groups, 'new'),
        'by_kind': {k: aggregate([g for g in groups if g['kind'] == k], 'new')
                    for k in sorted({g['kind'] for g in groups})},
        'by_site': {s: aggregate([g for g in groups if g['site'] == s], 'new')
                    for s in sorted({g['site'] for g in groups})},
        'hosts': hosts, 'groups': groups,
    }
    with output.open('x') as handle:
        json.dump(data, handle, sort_keys=True, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
