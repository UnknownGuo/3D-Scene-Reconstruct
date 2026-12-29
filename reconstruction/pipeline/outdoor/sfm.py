from ingest import *
import contextlib
import shutil
from tempfile import TemporaryDirectory
import pycolmap as pc,sqlite3
from scipy.spatial import cKDTree
from scene_pipeline.match_store import (
    feature_digest, match_counts, require_unsigned, require_unpublished, verify_matches,
)
def pairs(seq):
    world=np.array([[t.get('x',np.nan),t.get('y',np.nan)] for t in seq])
    footprints=world.copy()
    for i,q in enumerate(seq):
        pitch=q.get('gimbal_pitch');heading=q.get('gimbal_yaw');rel=q.get('rel_alt')
        if pitch is None or heading is None or rel is None or pitch>=-10 or rel<3:continue
        yaw=np.radians(heading);footprints[i]+=np.array([np.sin(yaw),np.cos(yaw)])*np.clip(rel/np.tan(-np.radians(pitch)),0,400)
    edge=set()
    def link(i,j):
        if i!=j:edge.add(tuple(sorted([int(i),int(j)])))
    for i in range(len(seq)):
        for t in [1,2,3,4,5,6,8,12,18,24]:
            if i+t<len(seq):link(i,i+t)
    for q,k in [(world,12),(footprints,22)]:
        ii=np.flatnonzero(np.isfinite(q).all(1))
        if len(ii)>1:
            _,nbr=cKDTree(q[ii]).query(q[ii],k=min(k+1,len(ii)))
            for i,row in zip(ii,ii[nbr]):
                for j in row:link(i,j)
    return [(seq[i]['name'],seq[j]['name']) for i,j in sorted(edge)]


def map_snapshot(root, photos, sparse, options, receipt):
    """Let the native mapper open a private copy, never the signed match store."""
    # PyCOLMAP may update SQLite's change counter even when all rows are
    # untouched. Keep the full file digest and the closed-store checks.
    with TemporaryDirectory(dir=root, prefix=".mapper-") as staging:
        snapshot = Path(staging) / "matches.db"
        shutil.copyfile(root / "matches.db", snapshot)
        require(sha(snapshot) == receipt["database"], "incomplete mapper copy")
        models = pc.incremental_mapping(snapshot, photos, sparse, options=options)
    require(load(root / "matches.json") == receipt, "changed match receipt during mapping")
    verify_matches(root, receipt["source"], receipt)
    return models


def extract(root,src):
    seq=[t for t in src['files'] if t['role']=='model']
    log('SIFT',len(seq))
    camera=pc.CameraMode.SINGLE if len(set(t['camera'] for t in seq))==1 else pc.CameraMode.PER_IMAGE
    db=root/'matches.db'; photos=root/'photos'
    # Decide whether native writers may run once, under the survey lock.
    # Re-extracting even unchanged features opens the database for writing.
    prior = {}
    for name in ("features", "matches", "models"):
        path = root / (name + ".json")
        require(not path.is_symlink(), f"linked {name} receipt")
        if path.exists():
            require(path.is_file(), f"invalid {name} receipt")
            record = load(path)
            require(isinstance(record, dict) and record.get("source") == src["digest"], "stale output")
            prior[name] = record
    match_receipt = prior.get("matches")
    if "models" not in prior:
        require_unpublished(root)
    if match_receipt is not None:
        verify_matches(root, src["digest"], match_receipt)
        require(feature_digest(root) == match_receipt.get("features_sha"), "changed feature receipt")
    t0=time.time()
    if "features" not in prior:
        require_unsigned(db)
        op=pc.FeatureExtractionOptions(num_threads=8,max_image_size=1600);op.sift.max_num_features=3200
        pc.extract_features(db,photos,camera_mode=camera,extraction_options=op,device=pc.Device.cpu)
        with contextlib.closing(sqlite3.connect(db)) as c: k=dict(c.execute('select images.name,keypoints.rows from images join keypoints using(image_id)'))
        require(set(k)==set(t['name'] for t in seq),'incomplete features')
        save(root/'features.json',dict(source=src['digest'],frames=k,sec=time.time()-t0,pycolmap=pc.__version__,camera=str(camera)))
    if match_receipt is None:
        require_unsigned(db)
        require(db.is_file(), "missing feature database")
        features_sha = feature_digest(root)
        t0=time.time();matching=pc.FeatureMatchingOptions(num_threads=10)
        if len(seq)<=180:
            method='exhaustive';n=len(seq)*(len(seq)-1)//2
            pc.match_exhaustive(db,matching_options=matching,device=pc.Device.cpu)
        else:
            method='sequence-position-view';m=pairs(seq);n=len(m);pth=root/'pairs.txt'
            pth.write_text(''.join(f'{i} {j}\n' for i,j in m));log(method,n)
            opt=pc.ImportedPairingOptions(match_list_path=pth,block_size=512)
            pc.match_image_pairs(db,matching_options=matching,pairing_options=opt,device=pc.Device.cpu)
        valid,total = match_counts(db)
        require(0 < valid <= total,'no matches or inconsistent database')
        require(feature_digest(root) == features_sha, "changed feature receipt during matching")
        match_receipt = dict(source=src['digest'], features_sha=features_sha, sec=time.time()-t0, schedule=method,
                             requested=n, tested=total, verified15=valid, database=sha(db))
        save(root/'matches.json', match_receipt)
    matches_sha = sha(root / "matches.json")
    if "models" in prior:
        require(prior["models"].get("matches_sha") == matches_sha, "changed model matching inputs")
    else:
        opts=pc.IncrementalPipelineOptions();opts.num_threads=8;opts.random_seed=73;opts.mapper.random_seed=73;opts.triangulation.random_seed=73
        if len(seq)>450:
            opts.ba_global_frames_ratio=1.25;opts.ba_global_points_ratio=1.25
        t0=time.time()
        sp=root/'sparse';sp.mkdir(exist_ok=True)
        models = map_snapshot(root, photos, sp, opts, match_receipt)
        sizes={i:model.num_reg_images() for i,model in models.items()}
        if not sizes:
            save(root/'failure.json',dict(stage='sparse',source=src['digest'],model_counts=sizes));raise ValueError('no reconstructed model')
        best=max(sizes,key=sizes.get);m=models[best]
        ids={m.images[i].name for i in m.reg_image_ids()}
        require(ids<=set(t['name'] for t in seq),'foreign image in model')
        rec=dict(source=src['digest'],matches_sha=matches_sha,index=best,model_counts=sizes,registered=len(ids),total=len(seq),missing=[t['name'] for t in seq if t['name'] not in ids],sec=time.time()-t0,points=m.num_points3D(),mean_reprojection_px=m.compute_mean_reprojection_error(),mean_track=m.compute_mean_track_length())
        save(root/'models.json',rec);log('sparse',rec['registered'],rec['total'],rec['points'],rec['mean_reprojection_px'])
    return pc.Reconstruction(root/'sparse'/str(load(root/'models.json')['index']))

if __name__=='__main__':
    task=sys.argv[1];root=path_for(task,sys.argv[2] if len(sys.argv)>2 else 'first')
    raw=Path(sys.argv[3]) if len(sys.argv)>3 else U/task/'images'
    with exclusive(root,'sfm'):
        if (root/'source.json').is_file():
            src,_=verified(root);require(Path(src['root'])==raw.resolve(),'different source')
            current={str(p.relative_to(raw)) for p in raw.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg')}
            require(current=={f['rel_path'] for f in src['files']},'changed source inventory')
        else:src=stage(task,raw,root)
        model=extract(root,src)
        log('mapped',model.num_reg_images())
