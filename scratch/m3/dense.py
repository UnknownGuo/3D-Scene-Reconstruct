"""Guarded Linux COLMAP runs and complete geometric depth/normal inventory."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image

from scratch.m3.train_workspace import digest, check_queue


def header(p):
    with p.open('rb') as f:
        parts = f.read(128).split(b'&',3)
    if len(parts) != 4 or not all(part.isdigit() for part in parts[:3]):
        raise ValueError(f'bad COLMAP header: {p}')
    w, h, c = map(int,parts[:3])
    offset = sum(map(len,parts[:3]))+3
    if (min(w,h) < 1 or c not in (1,3)
            or p.stat().st_size != offset+4*w*h*c):
        raise ValueError(f'invalid dimensions or truncated map: {p}')
    return w,h,c,offset


def pair(root, name, kind):
    depth = root/'stereo/depth_maps'/f'{name}.{kind}.bin'
    normal = root/'stereo/normal_maps'/f'{name}.{kind}.bin'
    w,h,c,d0 = header(depth)
    x,y,z,n0 = header(normal)
    if (w,h,c,z) != (x,y,1,3):
        raise ValueError(f'inconsistent shapes: {name}')
    return (depth,normal,w,h,d0,n0)


def inspect_pair(root, name):
    depth, normal, w,h,d0,n0 = pair(root,name,'geometric')
    dep = np.memmap(depth, mode='r', offset=d0, dtype='<f4')
    # COLMAP stores a planar channel layout, NOT interleaved triples.
    n = np.memmap(normal, mode='r', offset=n0, dtype='<f4').reshape(3,-1)
    if not np.isfinite(dep).all() or not np.isfinite(n).all():
        raise ValueError(f'nonfinite geometric samples: {name}')
    hit = dep > 0
    length_sq = np.einsum('ij,ij->j',n,n)
    valid = (length_sq>.9**2) & (length_sq<1.1**2)
    return dict(filename=name, width=w, height=h, positive_pixels=int(hit.sum()),
                valid_fraction=float(hit.mean()), paired_pixels=int((hit&valid).sum()),
                normal_fraction=float(valid.mean()),
                paired_given_positive=float((hit&valid).sum()/max(1,hit.sum())),
                depth_sha256=digest(depth), normal_sha256=digest(normal))


def inventory(ws,names):
    result = []
    suffix = '.geometric.bin'
    for folder in ['depth_maps','normal_maps']:
        actual = {p.name[:-len(suffix)] for p in (ws/'stereo'/folder).glob('*'+suffix)}
        if actual != set(names):
            raise ValueError(f'missing or unexpected geometric files in {folder}')
    for i,name in enumerate(names):
        result.append(inspect_pair(ws,name))
        if (i+1)%50==0:
            print('checked pairs',i+1,flush=True)
    out = ws/'inventory.csv'
    with out.open('w',newline='') as stream:
        w = csv.DictWriter(stream,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    summary = {'count': len(result),'sha256':digest(out),
               'empty': [r['filename'] for r in result if r['paired_pixels']==0]}
    for key in ['valid_fraction','normal_fraction','paired_given_positive']:
        summary[key+'_min_median_max'] = np.percentile([r[key] for r in result],[0,50,100]).tolist()
    (ws/'inventory.json').write_text(json.dumps(summary,indent=2)+'\n')
    if sum(r['paired_pixels'] for r in result) == 0:
        raise ValueError('all geometric maps empty')
    print(json.dumps(summary),flush=True)


def preflight(ws, inputs):
    cfg = json.loads((ws/'train_workspace.json').read_text())
    for rel, sha in cfg['sha256'].items():
        if digest(ws/rel) != sha:
            raise ValueError('workspace checksum changed: '+rel)
    names = check_queue(inputs,cfg['key'])
    if (cfg['input_csv'] != digest(inputs/(cfg['key']+'.csv'))
            or (ws/'stereo/fusion.cfg').read_text().splitlines()!=names
            or set(p.name for p in (ws/'images').iterdir()) != set(names)):
        raise ValueError('dense queue disagreement')
    return names


def check_gpu():
    info = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu',
                                    '--format=csv'],text=True)
    print(info,flush=True)
    jobs = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'],text=True).strip()
    if jobs:
        raise RuntimeError('GPU occupied; no attempt to interrupt other jobs')


def call(ws, name, args, binding):
    record = ws/(name+'.json')
    ident = dict(command=list(map(str,args)), workspace=digest(ws/'train_workspace.json'),
                 executable=digest(Path(shutil.which('colmap'))), inputs=binding)
    if record.exists():
        if json.loads(record.read_text())['identity'] != ident:
            raise ValueError('prior run has a different identity')
    log = ws/(name+'.log')
    state = dict(identity=ident, start=datetime.now(timezone.utc).isoformat())
    record.write_text(json.dumps(state,indent=2)+'\n')
    t = time.monotonic()
    with log.open('a') as stream:
        res = subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT)
    state.update(exit_code=res.returncode, seconds=time.monotonic()-t)
    record.write_text(json.dumps(state,indent=2)+'\n')
    res.check_returncode()
    print(name,'finished',round(state['seconds'],2),'seconds',flush=True)


def patch(ws, names, iterations, samples, step):
    images = {}
    pixels = 0
    for name in names:
        p = ws/'images'/name
        with Image.open(p) as image:
            pixels += image.width*image.height
        images[name] = digest(p)
    estimate = pixels*32
    existing = 0
    for kind in ('geometric','photometric'):
        for name in names:
            a = (ws/'stereo/depth_maps'/f'{name}.{kind}.bin').exists()
            b = (ws/'stereo/normal_maps'/f'{name}.{kind}.bin').exists()
            if a != b:
                raise ValueError(f'unpaired cached maps: {name}')
            if a:
                dp,npth,*_ = pair(ws,name,kind)
                existing += dp.stat().st_size+npth.stat().st_size
    if existing and not (ws/'patch.json').exists():
        raise ValueError('unbound map cache')
    if shutil.disk_usage(ws).free < estimate-existing+(12<<30):
        raise OSError('insufficient space for both depth passes and working files')
    args = ['colmap','patch_match_stereo','--workspace_path',ws,'--workspace_format','COLMAP',
            '--PatchMatchStereo.max_image_size','2048','--PatchMatchStereo.gpu_index','0',
            '--PatchMatchStereo.geom_consistency','1','--PatchMatchStereo.filter','1',
            '--PatchMatchStereo.cache_size','6','--PatchMatchStereo.window_step',str(step),
            '--PatchMatchStereo.num_iterations',str(iterations),
            '--PatchMatchStereo.num_samples',str(samples)]
    check_gpu()
    call(ws,'patch',args,images)
    inventory(ws,names)


def fuse(ws, cache_gb, threads):
    inv = json.loads((ws/'inventory.json').read_text())
    if inv['sha256'] != digest(ws/'inventory.csv'):
        raise ValueError('inventory changed')
    output = ws/'fused.ply'
    if output.exists() or (ws/'fused.ply.vis').exists():
        raise FileExistsError('refusing to overwrite previous fusion')
    args = ['colmap','stereo_fusion','--workspace_path',ws,'--workspace_format','COLMAP',
            '--input_type','geometric','--output_path',output,
            '--StereoFusion.min_num_pixels','3','--StereoFusion.max_image_size','2048',
            '--StereoFusion.num_threads',str(threads)]
    if cache_gb:
        args.extend(['--StereoFusion.use_cache','1','--StereoFusion.cache_size',str(cache_gb)])
    call(ws,'fusion',args,dict(inventory_sha256=inv['sha256']))
    with output.open('rb') as f:
        head = f.read(512).decode('ascii','ignore').split('end_header')[0]
    points = int(head.split('element vertex ')[1].split()[0])
    if points<=0:
        raise ValueError('empty fusion')
    print('points',points,'bytes',output.stat().st_size,flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['check','patch','inventory','fuse'])
    ap.add_argument('workspace',type=Path)
    ap.add_argument('inputs',type=Path)
    ap.add_argument('--iterations',type=int,default=5)
    ap.add_argument('--samples',type=int,default=15)
    ap.add_argument('--step',type=int,default=1)
    ap.add_argument('--threads',type=int,default=6)
    ap.add_argument('--cache-gb',type=int,default=0)
    a = ap.parse_args()
    ws = a.workspace.resolve()
    names = preflight(ws,a.inputs)
    print(a.action,ws,len(names),'train references',flush=True)
    if a.action=='patch':
        patch(ws,names,a.iterations,a.samples,a.step)
    elif a.action=='inventory':
        inventory(ws,names)
    elif a.action=='fuse':
        # Validate every pair even if a prior inventory exists.
        if (ws/'inventory.json').is_file():
            old = json.loads((ws/'inventory.json').read_text())
            for row in csv.DictReader((ws/'inventory.csv').open()):
                dp,npth,*_ = pair(ws,row['filename'],'geometric')
                if digest(dp)!=row['depth_sha256'] or digest(npth)!=row['normal_sha256']:
                    raise ValueError('changed depth/normal pair: '+row['filename'])
            if old['count']!=len(names):
                raise ValueError('invalid map count')
        else:
            inventory(ws,names)
        fuse(ws,a.cache_gb,a.threads)


if __name__ == '__main__':
    main()
