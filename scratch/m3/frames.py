"""Freeze test-free M3 queues, placing spatially separate L2 first."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scratch.m1.l1_select import read_images_bin_light


def freeze(frozen, old, model, output):
    rows = list(csv.DictReader(frozen.open(encoding='utf-8-sig')))
    known = {r['filename']:r for r in rows}
    if (len(known) != 1451 or len({r['global_index'] for r in rows}) != len(rows)
            or len({r['relative_path'] for r in rows}) != len(rows)):
        raise ValueError('expected 1451 unique A frames')
    poses = read_images_bin_light(model / 'images.bin')
    if set(known) != set(poses):
        raise ValueError('camera names disagree')
    for r in rows:
        m = int(r['global_index']) % 10
        if (r['split'] != {0:'test', 5:'val'}.get(m,'train') or r['region'] != 'A'
                or r['relative_path'] != r['flight'] + '/' + r['filename']):
            raise ValueError('frame split or identity mismatch')
    prev = list(csv.DictReader(old.open()))
    if len(prev) != 435 or len({r['filename'] for r in prev}) != 435 or any(
            r != known[r['filename']] or r['split'] != 'train' for r in prev):
        raise ValueError('M2 rows disagree with frozen data')
    used = {r['filename'] for r in prev}
    bbox = [-305., -185., 10., 140.]
    def l2(r):
        c, d = poses[r['filename']]
        v = np.array([np.clip(c[0], *bbox[:2]), np.clip(c[1], *bbox[2:]), -96.1]) - c
        dist = np.linalg.norm(v)
        return dist if d @ v >= 0.5 * dist else np.inf
    train = [r for r in rows if r['split'] == 'train']
    val = [r for r in rows if r['split'] == 'val']
    if len(train) != 1175 or len(val) != 136:
        raise ValueError('invalid frozen population')
    near = [r for r in train if l2(r)<=140 and r['filename'] not in used]
    ring = [r for r in train if 140<l2(r)<=157 and r['filename'] not in used]
    l2_names = {r['filename'] for r in near + ring}
    rest = [r for r in train if r['filename'] not in l2_names]
    queues = dict(L2=near+ring, L2_fusion=near, L2_val=[r for r in val if l2(r)<=157],
                  A=train, A_val=val, remaining=rest)
    audit = dict(frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
                 bbox_colmap_xyxy=bbox[::2]+bbox[1::2], plane_z=-96.1,
                 distances_m=[140,157], max_angle_deg=60,
                 split=dict(collections.Counter(r['split'] for r in rows)),
                 L1_L2_overlap=len(l2_names & used), tables={})
    for name, subset in queues.items():
        if not subset:
            raise ValueError('empty selection: '+name)
        p = output / (name+'.csv')
        with p.open('w', newline='',encoding='utf-8') as out:
            w = csv.DictWriter(out, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(subset)
        audit['tables'][name] = dict(rows=len(subset),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        if name in ('L2_fusion','A'):
            (output/(name+'.txt')).write_text(''.join(r['filename']+'\n' for r in subset))
    (output/'selection.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('frozen','old','model','output'):
        p.add_argument(arg,type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    freeze(**vars(args))
