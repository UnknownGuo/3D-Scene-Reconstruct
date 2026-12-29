from ingest import *
import shutil
from tempfile import TemporaryDirectory
import pycolmap as pc
from cameragroups import extract_new, image_groups, verify_features
from scipy.spatial import cKDTree
from scene_pipeline.match_store import (
    feature_digest, local_output, match_counts, require_unsigned, require_unpublished,
    verify_feature_binding, verify_match_inputs, verify_matches,
)
from scene_pipeline.sparse import PENDING, component_files, inventory, read_sparse, verify_sparse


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


def solve(root, photos, seq, receipt, matches_sha):
    """Publish the closed native tree and its recovery record in one rename."""
    opts = pc.IncrementalPipelineOptions()
    opts.num_threads = 8
    opts.random_seed = opts.mapper.random_seed = opts.triangulation.random_seed = 73
    if len(seq) > 450:
        opts.ba_global_frames_ratio = 1.25
        opts.ba_global_points_ratio = 1.25
    start = time.time()
    with TemporaryDirectory(dir=root, prefix=".mapper-") as staging:
        # Mapping can update the SQLite change counter even if no row changes.
        snapshot = Path(staging) / "matches.db"
        shutil.copyfile(root / "matches.db", snapshot)
        require(sha(snapshot) == receipt["database"], "incomplete mapper copy")
        sparse = Path(staging) / "sparse"
        sparse.mkdir()
        models = pc.incremental_mapping(snapshot, photos, sparse, options=opts)
        verify_match_inputs(root, receipt["source"], matches_sha)
        sizes = {str(i): model.num_reg_images() for i, model in models.items()}
        if not sizes:
            save(root / "failure.json", dict(stage="sparse", source=receipt["source"], model_counts=sizes))
            raise ValueError("no reconstructed model")
        files = inventory(sparse, sizes, published=False)
        approved = {row["name"] for row in seq}
        for key, model in models.items():
            names = [model.images[i].name for i in model.reg_image_ids()]
            require(len(names) == len(set(names)) and set(names) <= approved, "foreign image in model")
            # Compare to the actual in-memory solve, never to a reloaded model
            # (the reader can change serialization order).
            reference = Path(staging) / str(key)
            reference.mkdir()
            model.write_binary(reference)
            expected = {f"sparse/{key}/{k}": v for k, v in component_files(reference).items()}
            require(expected.items() <= files.items(), "sparse solver output mismatch")
        best = max(models, key=lambda i: sizes[str(i)])
        m = models[best]
        ids = {m.images[i].name for i in m.reg_image_ids()}
        record = dict(source=receipt["source"], matches_sha=matches_sha, files=files, index=best,
                      model_counts=sizes, registered=len(ids), total=len(seq),
                      missing=[t["name"] for t in seq if t["name"] not in ids],
                      sec=time.time()-start, points=m.num_points3D(),
                      mean_reprojection_px=m.compute_mean_reprojection_error(),
                      mean_track=m.compute_mean_track_length())
        save(sparse / "manifest.json", record)
        # Separate, transient commit record for the rename-to-receipt interval.
        save(root / PENDING, {"manifest": sha(sparse / "manifest.json")})
        sparse.rename(root / "sparse")


def extract(root,src):
    seq=[t for t in src['files'] if t['role']=='model']
    log('SIFT',len(seq))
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
    # Preflight signs the source, not the transient feature receipt. Either
    # workflow marker still distinguishes a managed batch from standalone SfM.
    managed = os.path.lexists(root / "workflow.json") or os.path.lexists(root / "receipts/intrinsics.json")
    by_group = managed and len(image_groups(seq)) > 1
    if by_group and "features" in prior:
        require(prior["features"].get("camera") == "grouped", "wrong managed intrinsics mode")
    match_receipt = prior.get("matches")
    if "models" in prior:
        return read_sparse(root, src["digest"])[0]
    require_unpublished(root)
    if match_receipt is not None:
        verify_matches(root, src["digest"], match_receipt)
        verify_feature_binding(root, match_receipt)
        verify_features(db, seq, prior["features"])
    t0=time.time()
    if "features" not in prior:
        features = extract_new(db, photos, seq, by_group=by_group)
        save(root / "features.json", dict(features, source=src["digest"], sec=time.time()-t0))
    if match_receipt is None:
        require_unsigned(db)
        require(db.is_file(), "missing feature database")
        features_sha = feature_digest(root)
        feature_inputs = load(root / "features.json")
        feature_data = verify_features(db, seq, feature_inputs)
        t0=time.time();matching=pc.FeatureMatchingOptions(num_threads=10)
        if len(seq)<=180:
            method='exhaustive';n=len(seq)*(len(seq)-1)//2
            pc.match_exhaustive(db,matching_options=matching,device=pc.Device.cpu)
        else:
            method='sequence-position-view';m=pairs(seq);n=len(m);pth=root/'pairs.txt'
            require(local_output(pth), "unsafe writable pair list")
            # A retry may replace a partial regular list, never open its inode for writing.
            with TemporaryDirectory(dir=root, prefix=".pairs-") as staging:
                pending = Path(staging) / pth.name
                pending.write_text("".join(f"{i} {j}\n" for i, j in m))
                pending.replace(pth)
            log(method,n)
            opt=pc.ImportedPairingOptions(match_list_path=pth,block_size=512)
            pc.match_image_pairs(db,matching_options=matching,pairing_options=opt,device=pc.Device.cpu)
        valid,total = match_counts(db)
        require(0 < valid <= total,'no matches or inconsistent database')
        require(feature_digest(root) == features_sha, "changed feature receipt during matching")
        verify_features(db, seq, feature_inputs)
        match_receipt = dict(source=src['digest'], features_sha=features_sha, feature_data=feature_data,
                             sec=time.time()-t0, schedule=method,
                             requested=n, tested=total, verified15=valid, database=sha(db))
        save(root/'matches.json', match_receipt)
    sparse = root / "sparse"
    require(not sparse.is_symlink() and (not sparse.exists() or sparse.is_dir()),
            "invalid sparse destination")
    if not sparse.exists() or not any(sparse.iterdir()):
        solve(root, photos, seq, match_receipt, sha(root / "matches.json"))
    # Only an intact, solver-issued manifest can bridge an interruption
    # between the directory rename and publication of the public receipt.
    record, _ = verify_sparse(root, src["digest"], recovering=True)
    save(root / "models.json", record)
    (root / PENDING).unlink()
    log("sparse", record["registered"], record["total"], record["points"], record["mean_reprojection_px"])
    return read_sparse(root, src["digest"])[0]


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
