"""V5 prompts, SAM2 and ADE on every registered image. No remote inference."""
from coreio import *
from collections import Counter
import importlib.metadata as pkg
from PIL import Image
from macro7 import attach_mask, area_limit, disabled_channels, validate_ade, validate_detections


def counts_match(record, actual):
    return (isinstance(record, dict) and all(type(v) is int for v in record.values())
            and record == {str(k): v for k, v in actual.items()})


def sidecar(path, name, key, digest, expected):
    # A completed legacy manifest may predate sidecars. If both exist, check both.
    receipt = path.with_suffix(".npz.receipt.json")
    if receipt.exists() or receipt.is_symlink() or expected is None:
        require(receipt.is_file() and not receipt.is_symlink(), "unverified mask " + name)
        row = load(receipt)
        require(isinstance(row, dict) and row.get("name") == name and row.get("source") == key
                and row.get("input_sha") == digest and isinstance(row.get("sha256"), str)
                and (expected is None or row["sha256"] == expected), "stale mask receipt " + name)
        return row["sha256"]
    return expected


def read_frame(path, name, digest, key, shape, expected_sha):
    """Use only a previously recorded digest, never a hash of untrusted cached bytes."""
    require(path.is_file() and not path.is_symlink() and isinstance(expected_sha, str),
            "unverified mask " + name)
    sidecar(path, name, key, digest, expected_sha)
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


def check_split(root, images):
    allowed = {r["name"] for r in load(root / "source.json")["files"] if r["role"] == "model"}
    planned = load(root / "dense_plan.json")["images"]
    require(isinstance(planned, list) and all(isinstance(n, str) for n in planned)
            and bool(images) and set(images) <= allowed and sorted(images) == sorted(planned),
            "segmentation split")


def signed_frames(root, images, *, pending_parent=None):
    """Verify ledger identity and totals, even for readers requesting only one frame."""
    check_split(root, images)
    from scene_pipeline.calibration import fusion_workspace
    owner = fusion_workspace(root, semantic=True, pending_parent=pending_parent).parent
    binding, manifest = owner / "masks/binding.json", owner / "semantic.json"
    require(not binding.is_symlink() and not manifest.is_symlink(), "linked mask binding")
    config, batch = load(binding), load(manifest)
    require(batch["source"] == fingerprint(config) and config.get("names") == images,
            "semantic cache mismatch")
    frames = frame_index(batch["frames"], images, "semantic.json")
    totals = Counter()
    for name, row in frames.items():
        counts = row.get("counts")
        require(isinstance(counts, dict) and all(type(v) is int and v > 0 for v in counts.values()),
                "invalid mask counts for " + name)
        totals.update(counts)
    require(counts_match(batch.get("counts"), totals), "batch mask counts differ")
    return batch, frames


def checked_frame(path, name, digest, key, shape, row):
    det, p = read_frame(path, name, digest, key, shape, row["sha256"])
    counts = Counter(ob["cid"] for ob in det if "mask" in ob)
    require(counts_match(row.get("counts"), counts), "mask counts differ for " + name)
    return det, p


def producer_inputs(images):
    """Resolve the current offline detector snapshot, SAM, ADE, code and package versions."""
    import sam2
    import t07_semantics as t
    from aux import WEIGHTS
    caps = [area_limit(c) for c in t.VOCAB]
    net='IDEA-Research/grounding-dino-base'
    from huggingface_hub import snapshot_download
    gp=Path(snapshot_download(net,local_files_only=True))
    weights=sorted(set(gp.glob('*.safetensors'))|set(gp.glob('*.bin'))|set(gp.glob('*.json')))
    require(any(x.suffix in ('.safetensors','.bin') for x in weights),'missing detection model')
    modules=[Path(t.__file__),P/'src/rc5/macro7.py',P/'src/rc5/matcher.py',P/'src/rc5/aux.py',Path(__file__),P/'configs/scene_vocab_macro7.json']
    # The installed Hydra search root is pkg://sam2. Bind its actual YAML
    # alongside the weights and distribution used by build_sam2.
    sam_config = Path(sam2.__file__).parent / t.SAM_CFG
    models=[*weights,Path(t.SAM_CKPT),sam_config,WEIGHTS/'model.safetensors',WEIGHTS/'config.json',WEIGHTS/'preprocessor_config.json']
    code={str(v.relative_to(P)):sha(v) for v in modules}
    binding=dict(code=code,area_caps=caps,weights={str(p):sha(p) for p in models},names=images,version={k:pkg.version(k) for k in ['torch','transformers','numpy','pillow','SAM-2']},prompt=t.PROMPT_OVERRIDE,building=.30,woody=.40,disabled=disabled_channels(t.VOCAB))
    return binding, gp


def producer_state(binding, snapshot):
    """Cheap in-process guard between full digests. Never used as a cache key."""
    # Check the detector directory too, since a new file can change loader selection.
    paths = [snapshot, *map(Path, binding["weights"]), *(P / rel for rel in binding["code"])]
    def identity(s):
        return s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns

    # stat() follows a link and misses a switch back to the original target.
    # Do not track mtimes of unrelated directories such as the process temp root.
    parts = {part for path in paths for part in (path, *path.parents)}
    links = {part: identity(part.lstat()) for part in parts if part.is_symlink()}
    return [identity(path.stat()) for path in paths], links


def load_sam(t, binding, *, device):
    """Hash and load the same open checkpoint, including for external symlinks."""
    path = Path(t.SAM_CKPT)
    with path.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        require(binding["weights"].get(str(path)) == digest, "SAM checkpoint changed before load")
        checkpoint.seek(0)
        return t.build_sam2(t.SAM_CFG, checkpoint, device=device)


def verify_completed(root):
    """A managed rerun must match the active producer, even from the geometry interpreter."""
    images = load(root / "undistorted.json")["images"]
    if GP == Path(sys.executable):
        key = fingerprint(producer_inputs(images)[0])
    else:
        # The geometry runtime need not have torch or the model cache resolver.
        # No inference, writes or GPU access are needed for this check.
        child_env = env()
        child_env["CUDA_VISIBLE_DEVICES"] = ""
        result = subprocess.run([GP, X / "semantic.py", "--binding", root],
                                env=child_env, cwd=X, stdout=subprocess.PIPE, text=True)
        require(result.returncode == 0, "cannot verify active segmentation model")
        key = result.stdout.strip()
    verify_frames(root, images, key)


def verify_frames(root, images, key):
    """Read-only consumers of archived observations use signed_frames, not a new producer."""
    batch, frames = signed_frames(root, images)
    require(batch["source"] == key, "mask cache mismatch")
    for name, digest in images.items():
        image = root / "mvs/images" / name
        require(sha(image) == digest, "wrong input " + name)
        with Image.open(image) as pic:
            shape = (pic.height, pic.width)
        path = root / "masks" / (Path(name).stem + ".npz")
        checked_frame(path, name, digest, batch["source"], shape, frames[name])


def predict(root):
    import t07_semantics as t
    from aux import LABELS,WEIGHTS,probs
    import torch
    t.MAX_BOXES=t.MAX_PER_CLASS=float("inf")
    d=root/'mvs'; images=load(root/'undistorted.json')['images']
    check_split(root, images)
    m = root / "masks"
    require(not m.is_symlink(), "linked mask directory")
    m.mkdir(exist_ok=True)
    binding, gp = producer_inputs(images)
    key=fingerprint(binding)
    record = m / 'binding.json'
    manifest = root / 'semantic.json'
    require(not record.is_symlink() and not manifest.is_symlink(), "linked mask binding")
    if record.exists():
        require(fingerprint(load(record)) == key, "mask cache mismatch")
    else:
        require(not manifest.exists() and not any(m.glob("*.npz*")), "missing mask binding")
        save(record, binding)
    if manifest.exists():
        return verify_frames(root, images, key)
    initial_state = producer_state(binding, gp)
    totals=Counter();per=[];before=time.monotonic();networks=False
    for i,(name,digest) in enumerate(images.items()):
        q=d/'images'/name;require(sha(q)==digest,'wrong input '+name)
        out=m/(Path(name).stem+'.npz')
        receipt = out.with_suffix('.npz.receipt.json')
        if out.is_file():
            frame_sha = sidecar(out, name, key, digest, None)
            with Image.open(q) as pic:
                shape = (pic.height, pic.width)
            det, _ = read_frame(out, name, digest, key, shape, frame_sha)
        else:
            if not networks:
                torch.manual_seed(73);torch.set_num_threads(4)
                proc=t.AutoProcessor.from_pretrained(str(gp),local_files_only=True)
                gd=t.AutoModelForZeroShotObjectDetection.from_pretrained(str(gp),local_files_only=True).cuda().eval()
                sam=t.SAM2ImagePredictor(load_sam(t, binding, device='cuda'))
                require(sha(WEIGHTS/'model.safetensors')=='6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9','ADE weights changed')
                seg=t.SegformerForSemanticSegmentation.from_pretrained(WEIGHTS,local_files_only=True).cuda().eval()
                ids=[[k for k,c in seg.config.id2label.items() if c in lab] for lab in LABELS]
                require(all(ids),'incomplete class map')
                cfg=load(WEIGHTS/'preprocessor_config.json');mu=np.array(cfg['image_mean'],'f');std=np.array(cfg['image_std'],'f')
                # A load that sees a different model cannot seed a valid retry.
                require(fingerprint(producer_inputs(images)[0]) == key
                        and producer_state(binding, gp) == initial_state,
                        "segmentation inputs changed during model loading")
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
                    attach_mask(ob, masks[0] > 0, sc[0], (h, w))
            validate_detections((h, w), det, name)
            validate_ade(prob, name)
            tmp=out.with_suffix('.npz.part')
            with tmp.open('wb') as f:
                np.savez_compressed(f,name=name,dets=json.dumps(det,allow_nan=False),candidates=json.dumps(raw,allow_nan=False),rgb_shape=arr.shape,p=prob,input_sha=digest,binding=key)
            # Publish the digest first. An interrupted write never leaves an unsigned final NPZ.
            frame_sha = sha(tmp)
            # Guard each new receipt, including when a later frame or the
            # final manifest fails. Earlier verified frames remain resumable.
            require(producer_state(binding, gp) == initial_state,
                    "segmentation inputs changed during prediction")
            save(receipt, dict(name=name, source=key, input_sha=digest, sha256=frame_sha))
            tmp.replace(out)
        cnt = Counter(ob['cid'] for ob in det if 'mask' in ob)
        totals.update(cnt)
        per.append(dict(name=name,counts=cnt,sha256=frame_sha))
        if i%5==0 or i+1==len(images):log('frame',i+1,'of',len(images),'masks',dict(totals),'sec',round(time.monotonic()-before))
    require(fingerprint(producer_inputs(images)[0]) == key, "segmentation inputs changed")
    save(manifest,dict(source=key,frames=per,counts=totals,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':
    if len(sys.argv) == 3 and sys.argv[1] == "--binding":
        image_map = load(Path(sys.argv[2]) / "undistorted.json")["images"]
        print(fingerprint(producer_inputs(image_map)[0]))
        sys.exit(0)
    root=path_for(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'first')
    with exclusive(root,'semantic'),gpu():predict(root)
