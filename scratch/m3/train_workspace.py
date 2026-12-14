"""Rebuild the dense donor graph from a frozen train subset, retaining calibrated poses."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

from scratch.m1.l1_select import read_images_bin_light


def digest(p):
    with p.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check_queue(inputs, key):
    cfg = json.loads((inputs/'selection.json').read_text())['tables'][key]
    src = inputs/(key+'.csv')
    if digest(src) != cfg['sha256']:
        raise ValueError('frozen queue digest mismatch')
    with src.open() as f:
        rows = list(csv.DictReader(f))
    names = [r['filename'] for r in rows]
    if (len(rows) != cfg['rows'] or len(set(names)) != len(rows)
            or len(set(r['global_index'] for r in rows)) != len(rows)
            or any(r['split'] != 'train' or int(r['global_index']) % 5 == 0
                   or r['region'] != 'A' or Path(r['filename']).name != r['filename'] for r in rows)
            or names != (inputs/(key+'.txt')).read_text().splitlines()):
        raise ValueError('invalid train selection')
    return names


def verify_geometry(ws, known, names):
    actual = read_images_bin_light(ws/'sparse/images.bin')
    if set(actual) != set(names) or set(p.name for p in (ws/'images').iterdir()) != set(names):
        raise ValueError('workspace camera/image membership mismatch')
    delta = max(np.abs(np.asarray(known[n])-np.asarray(actual[n])).max() for n in names)
    if not np.isfinite(delta) or delta > 1.e-9:
        raise ValueError(f'pose drift {delta}')
    return float(delta)


def prepare(source, inputs, key, ws, donors):
    names = check_queue(inputs, key)
    known = read_images_bin_light(source/'sparse/images.bin')
    if donors < 2 or donors >= len(names) or not set(names) <= set(known):
        raise ValueError('invalid donors or unregistered images')
    removed = sorted(set(known)-set(names))
    if not removed:
        raise ValueError('expected holdouts in original model')
    ws.mkdir(parents=True, exist_ok=False)
    for d in ['images', 'sparse', 'stereo/depth_maps', 'stereo/normal_maps',
              'stereo/consistency_graphs']:
        (ws/d).mkdir(parents=True)
    for n in names:
        (ws/'images'/n).symlink_to((source/'images'/n).resolve(strict=True))
    reject = ws/'drop.txt'
    reject.write_text('\n'.join(removed)+'\n')
    with (ws/'filter.log').open('w') as log:
        subprocess.run(['colmap', 'image_deleter', '--input_path', source/'sparse',
                        '--output_path', ws/'sparse', '--image_names_path', reject],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    delta = verify_geometry(ws, known, names)
    (ws/'stereo/fusion.cfg').write_text('\n'.join(names)+'\n')
    (ws/'stereo/patch-match.cfg').write_text(''.join(f'{n}\n__auto__, {donors}\n' for n in names))
    files = sorted((ws/'sparse').glob('*.bin')) + sorted((ws/'stereo').glob('*.cfg'))
    meta = dict(key=key, registration='historical shared SfM, restricted dense model',
                donor_pool='train only', references=len(names), excluded=len(removed),
                max_sources=donors, max_center_direction_diff=delta,
                source_images_bin=digest(source/'sparse/images.bin'),
                input_csv=digest(inputs/(key+'.csv')),
                sha256={str(p.relative_to(ws)): digest(p) for p in files})
    (ws/'train_workspace.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(f'{key} registered {len(names)} dropped {len(removed)} pose drift {delta:.3g}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('inputs', type=Path)
    ap.add_argument('key', choices=['L2_fusion', 'A'])
    ap.add_argument('workspace', type=Path)
    ap.add_argument('--donors', type=int, default=20)
    a = ap.parse_args()
    prepare(a.source, a.inputs, a.key, a.workspace, a.donors)
