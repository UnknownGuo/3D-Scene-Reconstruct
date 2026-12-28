"""Populate an isolated cache of registered training images while the CPU fuses depth.

Run only after the stereo job released the shared GPU. The original foreground
stage still checks every mask, the binding, and the inputs before use.
"""
from coreio import (COL, X, load, save, require, stamp, path_for, fingerprint, sha,
                    log, gpu, exclusive)
from pathlib import Path
import sys
import semantic
import json
from scene_pipeline.stereo import command, check_terminal


def binding(root):
    record = load(root/'source.json')
    plan = load(root/'dense_plan.json')
    names = load(root/'undistorted.json')['images']
    selected = {x['name'] for x in record['files'] if x['role'] == 'model'}
    require(record['digest'] == fingerprint(record['files']) == plan['source'], 'changed list')
    require(sorted(names) == plan['images'] and set(names) <= selected, 'wrong split')
    require(all(Path(n).name == n for n in names), 'unsafe frame name')
    require(len({Path(n).stem for n in names}) == len(names), 'collision')
    return dict(root=str(root), program=sha(semantic.__file__),
                source=sha(root/'source.json'), plan=sha(root/'dense_plan.json'),
                images=sha(root/'undistorted.json'), frames=len(names))


def prepare(root, work):
    require(not (root/'freeze.json').exists() and not (root/'evaluation').exists(), 'protected input')
    info = binding(root)
    ticket = work/'inputs.json'
    if ticket.exists():
        require(load(ticket) == info, 'changed inputs')
    else:
        require(not any(work.iterdir()), 'unknown cache directory')
        save(ticket, info)
    for n in ['source.json','dense_plan.json','undistorted.json','mvs/images']:
        p = work/n
        p.parent.mkdir(exist_ok=True, parents=True)
        if not p.is_symlink():
            require(not p.exists(), 'name collision')
            p.symlink_to(root/n)
        require(p.resolve() == (root/n).resolve(), 'wrong input path')
    return info


def available(root):
    return not any((root/n).exists() or (root/n).is_symlink()
                   for n in ['masks','semantic.json','freeze.json','evaluation'])


def publish(root, work):
    """The same flock as the regular GPU stage serializes both writers."""
    require(binding(root) == load(work/'inputs.json'), 'source drift')
    require(available(root), 'existing results must stay intact')
    batch = load(work/'semantic.json')
    frames = load(root/'undistorted.json')['images']
    masks = work/'masks'
    meta = load(masks/'binding.json')
    require(meta['names'] == frames and fingerprint(meta) == batch['source'], 'stale cache')
    require([r['name'] for r in batch['frames']] == list(frames), 'incomplete segmentation')
    for row in batch['frames']:
        path = masks / (Path(row['name']).stem + '.npz')
        require(path.is_file() and not path.is_symlink() and sha(path)==row['sha256'], 'bad frame')
    require(not masks.is_symlink() and available(root), 'destination occupied')
    masks.rename(root/'masks')
    save(work/'published.json',dict(time=stamp(), frames=len(frames), reference=sha(work/'semantic.json')))
    log('published for normal cache verification', len(frames))


def verify(root, work):
    expected = load(work/'published.json')
    require(expected['reference'] == sha(work/'semantic.json'), 'cache receipt')
    manifest, installed = [load(base/'semantic.json') for base in (work,root)]
    for k in ['frames','counts','source']:
        require(manifest[k] == installed[k], 'changed '+k)
    require(expected['frames'] == len(installed['frames']), 'missing frames')
    log('identical mask hashes',len(installed['frames']),'inference peak MiB',
        round(manifest['peak_MiB'],1),'cache validation peak MiB',round(installed['peak_MiB'],1))


def stereo_receipt(root):
    """Read safe_run's append-only records. A torn tail never revives an earlier success."""
    path = root / 'mvs.log.steps'
    before = sha(path)
    with path.open(encoding="utf-8") as f:
        events = [json.loads(line) for line in f]
    version = sha(root / 'dense_plan.json')
    plan = load(root / 'dense_plan.json')
    require(plan.get('binary') == sha(COL), 'stereo engine changed')
    expected = command(COL, root / 'mvs', plan['iterations'], plan['samples'])
    check_terminal(events, expected)
    binding = dict(plan=version, binary=plan["binary"])
    require(events[-1].get("binding") == binding, "unbound stereo event")
    require(before == sha(path) and version == sha(root / 'dense_plan.json'),
            'stereo history changed while reading')
    return dict(log=before, **binding)


def main(action, site, batch, label):
    root = path_for(site,batch)
    path_for(site,label)
    base = X/'checks'/site
    work = base/label
    require(work.resolve() == work and root.is_dir(), 'unsafe directory')
    if action == 'verify':
        return verify(root,work)
    require(action == 'prepare', 'unknown mode')
    with exclusive(base, 'prefetch-'+label), gpu():
        ticket = stereo_receipt(root)
        if not available(root):
            log('regular pipeline already owns the output')
            return
        work.mkdir(exist_ok=True)
        info = prepare(root,work)
        log('independent photo path',info['frames'])
        semantic.predict(work)
        require(stereo_receipt(root) == ticket, "stereo history changed before publication")
        publish(root,work)


if __name__ == '__main__':
    main(*sys.argv[1:])
