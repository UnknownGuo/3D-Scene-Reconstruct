from ingest import *
import shutil
from tempfile import TemporaryDirectory
from scene_pipeline.sparse import read_sparse, verify_sparse
from scene_pipeline.calibration import (
    calibration, checked_depth, dense_sources, fusion_selection, publish_fusion,
    verify_calibration, verify_fusion, metric_hashes, verify_metric,
)
def quality(d):
    return {k:stats(a) for k,a in zip(['x','y','z','xy','xyz'],[*(np.abs(d).T),np.linalg.norm(d[:,:2],axis=1),np.linalg.norm(d,axis=1)])}
def read_cam(p):
    with Image.open(p) as im:
        ex=im.getexif(); sub=ex.get_ifd(34665)
        return [str(ex.get(271,'')),str(ex.get(272,'')),num(sub.get(41989)),num(sub.get(37386)),im.width,im.height]
def estimate(a,b):
    require(len(a)>=4 and np.linalg.svd(a-a.mean(0),compute_uv=False)[1]>1e-6,'degenerate camera arc')
    import pycolmap as pc
    take=np.ones(len(a),bool)
    for _ in range(4):
        tr=pc.estimate_sim3d(a[take],b[take]);require(tr is not None and tr.scale>0,'metric fit failed')
        err=np.linalg.norm(a@tr.matrix()[:,:3].T+tr.translation-b,axis=1)
        new=err<max(.12,np.median(err)*3,np.percentile(err,65)*1.8)
        if new.sum()<max(len(a)*.7,4) or np.array_equal(take,new):break
        take=new
    return tr,take
def align(root):
    src,seq=verified(root)
    out=root/'metric'
    require(not out.is_symlink() and (not out.exists() or (out.is_dir() and not any(out.iterdir()))),
            "preserve existing metric files and use a fresh batch")
    m, model_sha = read_sparse(root, src["digest"])
    reg={m.images[j].name:m.images[j] for j in m.reg_image_ids()}
    cams=[];gps=[];names=[]
    for q in seq:
        if q['name'] in reg and 'x' in q:
            cams.append(reg[q['name']].projection_center());gps.append([q['x'],q['y'],q['z']]);names.append(q['name'])
    a=np.array(cams);b=np.array(gps);require(len(a)>=6,'need at least six registered camera positions')
    hold=np.arange(len(a))%4==0
    tr,inl=estimate(a[~hold],b[~hold]);err=a@tr.matrix()[:,:3].T+tr.translation-b
    span=np.linalg.norm(np.ptp(b[:,:2],0));require(span>1 and np.median(np.linalg.norm(err[hold],axis=1))<.2*span,'camera references inconsistent, metric unavailable')
    m.transform(tr)
    roll=quality(err[hold]);obs=[read_cam(root/'photos'/q['name']) for q in seq]
    table=[dict(profile=json.loads(n),n=count) for n,count in Counter(map(json.dumps,obs)).items()]
    with TemporaryDirectory(dir=root, prefix=".alignment-") as staging:
        metric = Path(staging) / "metric"
        metric.mkdir()
        m.write_text(metric)
        hashes = metric_hashes(metric)
        require(verify_sparse(root, src["digest"])[1]["sparse/manifest.json"] == model_sha,
                "changed sparse inputs during alignment")
        metric.rename(out)
    rec=dict(source=src['digest'],model_sha=model_sha,projection=src['origin'],scale=tr.scale,transform=tr.matrix(),total=len(a),registered=len(reg),withheld=int(hold.sum()),fitted=int(inl.sum()),residuals=roll,fit_residuals=quality(err[~hold]),delta=[dict(frame=n,err_m=v,excluded_from_fit=bool(h)) for n,v,h in zip(names,err,hold)],cameras=table,hashes=hashes)
    save(root/'alignment.json',rec);log('alignment',rec['projection']['source'],roll['xyz'],table)
    return reg
def checkmap(p,w,h,k):
    with p.open('rb') as f:
        offset = map_payload_offset(f, w, h, k)
    require(p.stat().st_size==offset+w*h*k*4,'short depth map')
    a=np.memmap(p,offset=offset,dtype='<f4',mode='r')
    require(np.isfinite(a).all(),'non-finite data')
    return int((a>0).sum()) if k==1 else None
def verify_images(root, names):
    images = root / 'mvs/images'
    bound = load(root / 'undistorted.json')
    require(sorted(p.name for p in images.iterdir()) == names and
            outputs_match(images, bound['images'], names), 'changed image')
    if 'calibration' in bound:
        verify_calibration(root)


def verify_maps(root, names):
    rows = frame_index(checked_depth(root)['frames'], names, 'depth.json')
    for folder, key in [('depth_maps', 'z_sha'), ('normal_maps', 'n_sha')]:
        maps = root / 'mvs/stereo' / folder
        hashes = {name + '.geometric.bin': row[key] for name, row in rows.items()}
        require(outputs_match(maps, hashes, {p.name for p in maps.glob('*.geometric.bin')}),
                'missing, alien or changed ' + folder)


def verify_alignment(root, source):
    record = load(root / "alignment.json")
    require(source == record["source"] and record["model_sha"] == sha(root / "models.json"),
            "alignment mismatch")
    owner = root
    if (root / "alignment.json").is_symlink():
        # Paired resolution trials explicitly inherit one complete, read-only job.
        owner = (root / "alignment.json").resolve().parent
        link = root / "link.json"
        require(link.is_file() and load(link).get("child") == source
                and load(link).get("cameras") == sha(owner / "alignment.json")
                and all((root / name).resolve() == owner / name for name in
                        ("alignment.json", "metric", "models.json", "features.json",
                         "matches.db", "matches.json", "sparse")), "split sparse handoff")
    verify_sparse(owner, source)
    verify_metric(root / "metric", record.get("hashes"))


def verify_completed(root):
    """Reopen a managed stage without launching a solver or replacing any receipts."""
    plan = load(root / "dense_plan.json")
    names = plan["images"]
    source = load(root / "source.json")
    verify_alignment(root, source["digest"])
    require(plan["source"] == source["digest"] and plan["alignment"] == sha(root / "alignment.json")
            and set(names) <= {t["name"] for t in source["files"] if t["role"] == "model"},
            "wrong dense inputs")
    verify_images(root, names)
    verify_maps(root, names)
    verify_fusion(root, load(root / "fusion.json"))


def run(root,maxdim=1440,numsrc=10,steps=3,samples=12):
    import pycolmap as pc
    from plyfile import PlyData
    dim=int(maxdim);require(480<=dim<=4096,'resolution')
    d=root/'mvs';rec=root/'metric'
    if not (root/'alignment.json').exists():align(root)
    src,seq=verified(root)
    verify_alignment(root, src['digest'])
    sparse=pc.Reconstruction(rec)
    names=sorted(sparse.images[i].name for i in sparse.reg_image_ids())
    require(set(names)<={t['name'] for t in seq},'not a model frame')
    spec=dict(algorithm='photometric-geometric',source=src['digest'],alignment=sha(root/'alignment.json'),binary=sha(COL),dim=dim,numsrc=numsrc,iterations=steps,samples=samples,images=names)
    flag=root/'dense_plan.json'
    if flag.is_file():require(load(flag)==spec,'choose a fresh directory to change dense inputs')
    else:save(flag,spec)
    if not (root/'undistorted.json').exists():
        r=safe_run([COL,'image_undistorter','--image_path',root/'photos','--input_path',rec,'--output_path',d,'--max_image_size',dim,'--num_patch_match_src_images',numsrc],root/'undistort.log',env())
        require(sorted(p.name for p in (d/'images').iterdir())==names,'undistorted subset')
        save(root/'undistorted.json',dict(metadata=r,images={n:sha(d/'images'/n) for n in names},
                                           calibration=calibration(d)))
    else:
        verify_images(root, names)
    if not (root/'depth.json').exists():
        with gpu():
            from scene_pipeline.stereo import command
            binding = dict(plan=sha(flag), binary=spec["binary"])
            q = safe_run(command(COL, d, steps, samples), root/'mvs.log', env(), binding=binding)
            require(binding == dict(plan=sha(flag), binary=sha(COL)), "changed stereo job")
        checks=[];dp=d/'stereo/depth_maps';npth=d/'stereo/normal_maps'
        for path in [dp,npth]:require(set(p.name for p in path.glob('*.geometric.bin'))=={n+'.geometric.bin' for n in names},'missing or alien depth/normal')
        for n in names:
            f=dp/(n+'.geometric.bin');g=npth/f.name
            with Image.open(d/'images'/n) as im:w,h=im.size
            pos=checkmap(f,w,h,1);checkmap(g,w,h,3)
            checks.append(dict(name=n,pixels=w*h,positive=pos,z_sha=sha(f),n_sha=sha(g),size=[w,h]))
        save(root/'depth.json',dict(frames=checks,execution=q,valid_fraction=sum(i['positive'] for i in checks)/sum(i['pixels'] for i in checks)))
    else:
        verify_maps(root, names)
    if not (root/'fusion.json').exists():
        params, inputs = sha(flag), dense_sources(root)
        config = fusion_selection(d, names)
        dst=d/'fused.ply';tmp=d/'output.part.ply'
        vis = tmp.with_suffix(".ply.vis")
        published_vis = dst.with_suffix(".ply.vis")
        require(not any(f.exists() or f.is_symlink() for f in (tmp, vis, dst, published_vis)),
                "preserve incomplete fusion before restarting")
        q=safe_run([COL,'stereo_fusion','--workspace_path',d,'--input_type','geometric','--output_path',tmp,'--StereoFusion.num_threads',6,'--StereoFusion.use_cache',int(len(names)>200),'--StereoFusion.cache_size',6],root/'fusion.log',env())
        require(tmp.is_file() and not tmp.is_symlink(), 'missing fusion output')
        a=PlyData.read(tmp)['vertex']
        require(a.count>0 and all(np.isfinite(a[k]).all() for k in ['x','y','z','nx','ny','nz']),'invalid fusion')
        require(vis.is_file() and not vis.is_symlink() and vis.stat().st_size > 0,
                "current fusion did not produce visibility")
        visibility = sha(vis)
        verify_alignment(root, src['digest'])
        verify_images(root, names)
        verify_maps(root, names)
        require(config == fusion_selection(d, names)
                and sha(flag) == params and dense_sources(root) == inputs, 'fusion inputs changed')
        tmp.replace(dst)
        vis.replace(published_vis)
        publish_fusion(root, params=params, points=a.count, cloud=sha(dst), execution=q,
                       inputs=inputs, visibility=visibility, selection=config)
    fusion = load(root/'fusion.json')
    verify_fusion(root, fusion)
    log('done', root, fusion['points'])
if __name__=='__main__':
    task=sys.argv[1];root=path_for(task,sys.argv[2] if len(sys.argv)>2 else 'first')
    with exclusive(root,'dense'):run(root)
