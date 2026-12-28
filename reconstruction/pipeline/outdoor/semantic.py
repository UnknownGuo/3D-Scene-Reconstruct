"""V5 prompts, SAM2 and ADE on every registered image. No remote inference."""
from coreio import *
from collections import Counter
import importlib.metadata as pkg
from PIL import Image
from macro7 import disabled_channels, validate_ade, validate_detections


def read_frame(path, name, digest, key, shape, expected_sha):
    """Use only a previously recorded digest, never a hash of untrusted cached bytes."""
    with path.open('rb') as stream:
        require(hashlib.file_digest(stream, 'sha256').hexdigest() == expected_sha, 'different mask ' + name)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as rec:
            require(str(rec['binding']) == key and str(rec['input_sha']) == digest and
                    str(rec['name']) == name, 'stale frame ' + name)
            rgb = rec['rgb_shape']
            require(rgb.shape == (3,) and rgb.dtype.kind in 'iu' and tuple(rgb) == (*shape, 3),
                    'mask dimension ' + name)
            det, p = json.loads(str(rec['dets'])), rec['p']
    validate_detections(shape, det, name)
    validate_ade(p, name)
    return det, p


def predict(root):
    import t07_semantics as t
    from aux import LABELS,WEIGHTS,probs
    import torch
    t.MAX_BOXES=t.MAX_PER_CLASS=float("inf")
    d=root/'mvs'; images=load(root/'undistorted.json')['images']
    allowed={r['name'] for r in load(root/'source.json')['files'] if r['role']=='model'}
    require(set(images)<=allowed and set(images)==set(load(root/'dense_plan.json')['images']),'segmentation split')
    m=root/'masks';m.mkdir(exist_ok=True)
    net='IDEA-Research/grounding-dino-base'
    from huggingface_hub import snapshot_download
    gp=Path(snapshot_download(net,local_files_only=True))
    weights=sorted(set(gp.glob('*.safetensors'))|set(gp.glob('*.bin'))|set(gp.glob('*.json')))
    require(any(x.suffix in ('.safetensors','.bin') for x in weights),'missing detection model')
    modules=[Path(t.__file__),P/'src/rc5/macro7.py',P/'src/rc5/matcher.py',P/'src/rc5/aux.py',Path(__file__),P/'configs/scene_vocab_macro7.json']
    models=[*weights,Path(t.SAM_CKPT),WEIGHTS/'model.safetensors',WEIGHTS/'config.json',WEIGHTS/'preprocessor_config.json']
    code={str(v.relative_to(P)):sha(v) for v in modules}
    binding=dict(code=code,weights={str(p):sha(p) for p in models},names=images,version={k:pkg.version(k) for k in ['torch','transformers','numpy','pillow']},prompt=t.PROMPT_OVERRIDE,building=.30,woody=.40,disabled=disabled_channels(t.VOCAB))
    key=fingerprint(binding)
    if (m/'binding.json').exists():require(fingerprint(load(m/'binding.json'))==key,'mask cache mismatch')
    else:save(m/'binding.json',binding)
    manifest = root / 'semantic.json'
    completed = None
    if manifest.exists():
        batch = load(manifest)
        require(batch['source'] == key, 'semantic cache mismatch')
        completed = frame_index(batch['frames'], images, 'semantic.json')
    totals=Counter();per=[];before=time.monotonic();networks=False
    for i,(name,digest) in enumerate(images.items()):
        q=d/'images'/name;require(sha(q)==digest,'wrong input '+name)
        out=m/(Path(name).stem+'.npz')
        receipt = out.with_suffix('.npz.receipt.json')
        if out.is_file():
            # A complete manifest can predate per-frame receipts. Keep it read-only.
            if completed is not None:
                frame_sha = completed[name]['sha256']
            else:
                require(receipt.is_file(), 'unverified mask ' + name)
                row = load(receipt)
                require(row['name'] == name and row['source'] == key and row['input_sha'] == digest,
                        'stale mask receipt ' + name)
                frame_sha = row['sha256']
            with Image.open(q) as pic:
                shape = (pic.height, pic.width)
            det, _ = read_frame(out, name, digest, key, shape, frame_sha)
        else:
            require(completed is None, 'missing completed mask ' + name)
            if not networks:
                torch.manual_seed(73);torch.set_num_threads(4)
                proc=t.AutoProcessor.from_pretrained(str(gp),local_files_only=True)
                gd=t.AutoModelForZeroShotObjectDetection.from_pretrained(str(gp),local_files_only=True).cuda().eval()
                sam=t.SAM2ImagePredictor(t.build_sam2(t.SAM_CFG,t.SAM_CKPT,device='cuda'))
                require(sha(WEIGHTS/'model.safetensors')=='6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9','ADE weights changed')
                seg=t.SegformerForSemanticSegmentation.from_pretrained(WEIGHTS,local_files_only=True).cuda().eval()
                ids=[[k for k,c in seg.config.id2label.items() if c in lab] for lab in LABELS]
                require(all(ids),'incomplete class map')
                cfg=load(WEIGHTS/'preprocessor_config.json');mu=np.array(cfg['image_mean'],'f');std=np.array(cfg['image_std'],'f')
                networks=True
            with Image.open(q) as pic:
                rgb=pic.convert('RGB')
                small=(np.asarray(rgb.resize((512,512),Image.Resampling.BILINEAR),'f')/255.-mu)/std
                arr=np.ascontiguousarray(rgb);h,w=arr.shape[:2]
            raw=t.detect(arr,proc,gd,t.VOCAB,True,True)
            det=t.filtering(raw,.30,.40)
            with torch.inference_mode():
                x=torch.from_numpy(small[None]).permute(0,3,1,2).cuda()
                pp=probs(seg(x).logits,ids)
                require(torch.isfinite(pp).all().item() and pp.sum(1).max().item()<=1.001,'invalid ADE')
                prob=pp[0].mul(255).round().byte().cpu().numpy()
                prob[disabled_channels(t.VOCAB)] = 0
                if det:sam.set_image(arr)
                count=Counter()
                for ob in det:
                    cid=ob['cid'];count[cid]+=1;ob['cap5']=count[cid]<=5 or cid==7
                    box=np.array(ob['box'],np.float32);box=np.clip(box,[0,0,0,0],[w,h,w,h])
                    if min(box[2:]-box[:2])<1:continue
                    masks,sc,_=sam.predict(box=box.astype('f'),multimask_output=False)
                    a=masks[0]>0
                    if a.sum()<100:continue
                    y,x0=np.where(a);xi,yi=int(x0.min()),int(y.min())
                    cut=a[yi:y.max()+1,xi:x0.max()+1]
                    ob['mask']=dict(x=xi,y=yi,w=cut.shape[1],h=cut.shape[0],q=float(sc[0]),px=int(cut.sum()),data=np.packbits(cut).tobytes().hex())
            validate_detections((h, w), det, name)
            validate_ade(prob, name)
            tmp=out.with_suffix('.npz.part')
            with tmp.open('wb') as f:
                np.savez_compressed(f,name=name,dets=json.dumps(det,allow_nan=False),candidates=json.dumps(raw,allow_nan=False),rgb_shape=arr.shape,p=prob,input_sha=digest,binding=key)
            # Publish the digest first. An interrupted write never leaves an unsigned final NPZ.
            frame_sha = sha(tmp)
            save(receipt, dict(name=name, source=key, input_sha=digest, sha256=frame_sha))
            tmp.replace(out)
        cnt = Counter(ob['cid'] for ob in det if 'mask' in ob)
        if completed is not None:
            require(completed[name].get('counts') == {str(k): v for k, v in cnt.items()},
                    'mask counts differ for ' + name)
        totals.update(cnt)
        per.append(dict(name=name,counts=cnt,sha256=frame_sha))
        if i%5==0 or i+1==len(images):log('frame',i+1,'of',len(images),'masks',dict(totals),'sec',round(time.monotonic()-before))
    if completed is not None:
        require(batch.get('counts') == {str(k): v for k, v in totals.items()}, 'batch mask counts differ')
    else:
        save(manifest,dict(source=key,frames=per,counts=totals,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':
    root=path_for(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'first')
    with exclusive(root,'semantic'),gpu():predict(root)
