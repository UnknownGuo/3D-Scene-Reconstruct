"""For new runs only. One intrinsics ID per physical image group, including mixed resolutions."""
from coreio import *
from collections import defaultdict
import sqlite3
from scene_pipeline.match_store import require_unsigned
def grouped(db,photos,seq):
    import pycolmap as pc
    require_unsigned(db)
    groups=defaultdict(list)
    for row in seq:groups[row['camera']].append(row['name'])
    op=pc.FeatureExtractionOptions(num_threads=8,max_image_size=1600)
    op.sift.max_num_features=3200
    for _,names in sorted(groups.items()):
        pc.extract_features(db,photos,image_names=names,camera_mode=pc.CameraMode.SINGLE,extraction_options=op,device=pc.Device.cpu)
    with sqlite3.connect(db) as c:
        ids={r[0]:(r[1],r[2],r[3]) for r in c.execute('select i.name,i.camera_id,c.width,c.height from images i join cameras c using(camera_id)')}
        k=dict(c.execute('select images.name,keypoints.rows from images join keypoints using(image_id)'))
    require(len(k)==len(ids)==len(seq),'incomplete features')
    for r in seq:require(ids[r['name']][1:]==(r['w'],r['h']),'image group assigned wrong dimensions')
    distinct={g:sorted({ids[n][0] for n in names}) for g,names in groups.items()}
    require(all(len(v)==1 for v in distinct.values()) and len({v[0] for v in distinct.values()})==len(distinct),'intrinsics group collision')
    return dict(frames=k,group_to_camera={g:li[0] for g,li in distinct.items()},camera='grouped',pycolmap=pc.__version__)
def prepare(root,src):
    seq=[r for r in src['files'] if r['role']=='model']
    if (root/'features.json').exists() or len({t['camera'] for t in seq})<2:return
    start=time.time();out=grouped(root/'matches.db',root/'photos',seq)
    save(root/'features.json',dict(out,source=src['digest'],sec=time.time()-start))
