from ingest import *
import pycolmap as pc,sqlite3
from scipy.spatial import cKDTree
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
def extract(root,src):
    seq=[t for t in src['files'] if t['role']=='model']
    log('SIFT',len(seq))
    camera=pc.CameraMode.SINGLE if len(set(t['camera'] for t in seq))==1 else pc.CameraMode.PER_IMAGE
    db=root/'matches.db'; photos=root/'photos'
    for q in ('features','matches','models'):
        path=root/(q+'.json')
        if path.exists():
            receipt=load(path)
            require(receipt['source']==src['digest'],'stale output')
            if q=='matches':
                # Older runs wrote a success receipt even when matching failed.
                count=receipt.get('verified15')
                require(type(count) is int and count>0,'no matches in cached receipt')
    t0=time.time()
    if not (root/'features.json').exists():
        op=pc.FeatureExtractionOptions(num_threads=8,max_image_size=1600);op.sift.max_num_features=3200
        pc.extract_features(db,photos,camera_mode=camera,extraction_options=op,device=pc.Device.cpu)
        with sqlite3.connect(db) as c: k=dict(c.execute('select images.name,keypoints.rows from images join keypoints using(image_id)'))
        require(set(k)==set(t['name'] for t in seq),'incomplete features')
        save(root/'features.json',dict(source=src['digest'],frames=k,sec=time.time()-t0,pycolmap=pc.__version__,camera=str(camera)))
    if not (root/'matches.json').exists():
        t0=time.time();matching=pc.FeatureMatchingOptions(num_threads=10)
        if len(seq)<=180:
            method='exhaustive';n=len(seq)*(len(seq)-1)//2
            pc.match_exhaustive(db,matching_options=matching,device=pc.Device.cpu)
        else:
            method='sequence-position-view';m=pairs(seq);n=len(m);pth=root/'pairs.txt'
            pth.write_text(''.join(f'{i} {j}\n' for i,j in m));log(method,n)
            opt=pc.ImportedPairingOptions(match_list_path=pth,block_size=512)
            pc.match_image_pairs(db,matching_options=matching,pairing_options=opt,device=pc.Device.cpu)
        with sqlite3.connect(db) as c:
            valid=c.execute('select count(*) from two_view_geometries where rows>=15').fetchone()[0]
            total=c.execute('select count(*) from matches').fetchone()[0]
        require(valid>0,'no matches')
        save(root/'matches.json',dict(source=src['digest'],sec=time.time()-t0,schedule=method,requested=n,tested=total,verified15=valid))
    if not (root/'models.json').exists():
        opts=pc.IncrementalPipelineOptions();opts.num_threads=8;opts.random_seed=73;opts.mapper.random_seed=73;opts.triangulation.random_seed=73
        if len(seq)>450:
            opts.ba_global_frames_ratio=1.25;opts.ba_global_points_ratio=1.25
        t0=time.time()
        sp=root/'sparse';sp.mkdir(exist_ok=True)
        models=pc.incremental_mapping(db,photos,sp,options=opts)
        sizes={i:model.num_reg_images() for i,model in models.items()}
        if not sizes:
            save(root/'failure.json',dict(stage='sparse',source=src['digest'],model_counts=sizes));raise ValueError('no reconstructed model')
        best=max(sizes,key=sizes.get);m=models[best]
        ids={m.images[i].name for i in m.reg_image_ids()}
        require(ids<=set(t['name'] for t in seq),'foreign image in model')
        rec=dict(source=src['digest'],index=best,model_counts=sizes,registered=len(ids),total=len(seq),missing=[t['name'] for t in seq if t['name'] not in ids],sec=time.time()-t0,points=m.num_points3D(),mean_reprojection_px=m.compute_mean_reprojection_error(),mean_track=m.compute_mean_track_length())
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
