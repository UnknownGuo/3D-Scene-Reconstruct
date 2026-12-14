"""One Hunyuan3D-2mini shape from a reviewed native-scale training crop."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from common import _sha256_file

WEIGHTS = "3cc66f3bea33e4062b7dbc875ffe1d70c4888914aec3e91b60f94e9bd01b522b"
CONFIG = "cabcba7f6115752c8fe5b370e12bf714936f70377a8a80f151872f76c2d64609"


def validate(img, models):
    info = json.loads((img.parent/'native_sam.json').read_text())
    rows = [r for r in info['candidates'] if r['filename']==img.name]
    if len(rows)!=1 or rows[0]['rgba_sha256']!=_sha256_file(img) or rows[0]['gi']%5==0:
        raise ValueError('no unique, matching train crop')
    with Image.open(img) as raw:
        if (raw.mode!='RGBA' or rows[0]['touches_border'] or rows[0]['pixels']<=0
                or (np.array(raw)[:,:,3]>0).sum()!=rows[0]['pixels']):
            raise ValueError('invalid mask')
        image=raw.copy()
    weights, config = models/'model.fp16.safetensors', models/'config.yaml'
    if _sha256_file(weights)!=WEIGHTS or _sha256_file(config)!=CONFIG:
        raise ValueError('Hunyuan checkpoint or architecture hash mismatch')
    return image, rows[0], str(weights), str(config)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('models',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--grid',type=int,default=256)
    p.add_argument('--chunks',type=int,default=6000)
    p.add_argument('--preflight',action='store_true')
    args=p.parse_args()
    image,row,weights,config=validate(args.image,args.models)
    if args.preflight:
        print('validated',row['filename'],row['pixels'],WEIGHTS)
        return
    from scratch.m3.dense import check_gpu
    check_gpu()
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline as H
    if not torch.cuda.is_available():
        raise RuntimeError('no CUDA')
    args.dest.mkdir(exist_ok=False,parents=True)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    pipeline=H.from_single_file(weights,config,use_safetensors=True,device='cuda',dtype=torch.float16)
    for module in (pipeline.model,pipeline.vae,pipeline.conditioner):
        module.eval()
    load_done=time.perf_counter()
    mesh=pipeline(image=image,num_inference_steps=args.steps,octree_resolution=args.grid,
                  generator=torch.Generator(device='cuda').manual_seed(args.seed),
                  num_chunks=args.chunks,enable_pbar=False,output_type='trimesh')[0]
    torch.cuda.synchronize()
    t=time.perf_counter()
    if mesh is None or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError('no generated surface')
    out=args.dest/'raw.glb'
    mesh.export(str(out))
    meta=dict(model='tencent/Hunyuan3D-2mini',output='shape only, unscaled, not observed',
              revision='f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6',checkpoint_sha256=WEIGHTS,
              config_sha256=CONFIG,seed=args.seed,steps=args.steps,grid=args.grid,chunks=args.chunks,
              crop=row,device=torch.cuda.get_device_name(),torch_version=torch.__version__,
              peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
              peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,load_s=load_done-start,
              generation_s=t-load_done,faces=len(mesh.faces),vertices=len(mesh.vertices),
              watertight=bool(mesh.is_watertight),bounds=mesh.bounds.tolist(),sha256=_sha256_file(out))
    (args.dest/'generation.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta),flush=True)


if __name__=='__main__':
    main()
