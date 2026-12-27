"""Manifest-based photogrammetry. Input is an explicit raw catalog, not a
known scene name or a previous reconstruction. No prior pilot is required."""
from coreio import *
from collections import Counter
import concurrent.futures
W=Path(os.environ['W']);BASE=W/'meta/stage3'
def settings(config):
    require(re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',config),'config key')
    cfg=load(BASE/(config+'.json'))
    for k in ('key','run'):require(re.fullmatch(r'[A-Za-z0-9_-]{1,62}',cfg[k]),'run key')
    path=BASE/cfg['catalog']
    require(path.resolve().parent==BASE and sha(path)==cfg['catalog_sha256'],'catalog mismatch')
    data=load(path);source=Path(data['root'])
    require(source.resolve()==source and source.is_dir(),'raw source location')
    require(not source.is_relative_to(P/'runs') and not source.is_relative_to(P.parent/'coarse'),'protected source')
    for file,h in zip(data['authorization'],data['source_digests']):require(sha(file)==h,('changed parent',file))
    require(len(data['authorization'])==len(data['source_digests'])>0,'missing provenance')
    names=[r['rel_path']for r in data['rows']]
    require(len(names)==len(set(names)) and all(not Path(v).is_absolute() and '..'not in Path(v).parts for v in names),'ambiguous inventory')
    valid=[r for r in data['rows'] if r['role']in ('model','check','reserve')]
    require(len({r['sha256']for r in valid})==len(valid),'identical exposure between sets')
    require({r['role']for r in valid}=={'model','check','reserve'},'separate roles')
    require(not any(len({r['role']for r in valid if r['flight_group']==g})>1 for g in {r['flight_group']for r in valid}),'flight leg leakage')
    root=W/'survey'/cfg['key']/cfg['run']
    require(root.resolve()==root,'linked job root')
    return cfg,data,root
def stage(cfg,manifest,root):
    import ingest
    if (root/'source.json').is_file():
        record,models=ingest.verified(root)
        require(record['catalog_sha256']==cfg['catalog_sha256']and record['root']==manifest['root'],'raw catalog drift')
        require({(r['rel_path'],r['sha256'])for r in models}=={(v['rel_path'],v['sha256'])for v in manifest['rows']if v['role']=='model'},'unapproved input')
        return record
    raw=Path(manifest['root'])
    def index(row):
        p=raw/row['rel_path']
        require(row['role']=='model'and p.resolve()==p and p.suffix.lower()in ('.jpg','.jpeg'),'not registered modeling RGB')
        t=ingest.index_one(p,raw)
        # Some DJI cameras write RDF element content rather than attribute values.
        with p.open('rb') as f:header=f.read(160000)
        for field,tag in [('gimbal_yaw','GimbalYawDegree'),('gimbal_pitch','GimbalPitchDegree'),('rel_alt','RelativeAltitude')]:
            if t.get(field) is not None:continue
            match=re.search(('<drone-dji:'+tag+'>([-+.0-9]+)</').encode(),header)
            if match:t[field]=float(match[1])
        require(t['sha256']==row['sha256'] and t['rel_path']==row['rel_path'] and min(t['w'],t['h'])>500,'input hash or size')
        t.update(role='model',flight_group=row['flight_group'])
        return t
    modeling=[t for t in manifest['rows']if t['role']=='model']
    with concurrent.futures.ThreadPoolExecutor(3)as pool:rows=list(pool.map(index,modeling))
    rows.sort(key=lambda r:(r['dt'],r['rel_path']));sensors=sorted({r['group'] for r in rows})
    for i,r in enumerate(rows):
        r.update(name='F%06d.JPG'%i,camera=sensors.index(r['group']))
    origin=ingest.localize(rows)
    record=dict(key=cfg['key'],root=raw,files=rows,digest=fingerprint(rows),origin=origin,counts=Counter(t['role']for t in rows),cameras=Counter(t['group']for t in rows),
        sources=Counter(t['method']for t in rows),resolutions=Counter(str(t['w'])+'x'+str(t['h'])for t in rows),catalog_sha256=cfg['catalog_sha256'],scope=cfg['scope'])
    target=root/'photos';target.mkdir(exist_ok=True)
    for r in rows:
        path=target/r['name'];original=raw/r['rel_path']
        if not path.is_symlink():path.symlink_to(original)
        require(path.resolve()==original,'unexpected target')
    save(root/'source.json',record);record,seq=ingest.verified(root)
    log('RAW',cfg['key'],len(seq),'training views',record['cameras'],origin['source'])
    return record
def run(cmd,config):
    cfg,data,root=settings(config)
    require(not (root/'frozen_result.json').exists(),'frozen model')
    if cfg['scope']=='unseen':
        from preregister import check_code
        check_code(config)
    with exclusive(root,'photo'):
        if cmd in ('inspect','sparse','dense','photogrammetry'):
            import ingest,sfm,cameragroups,dense
            record=stage(cfg,data,root)
            if cmd=='inspect':return
            if cmd in ('sparse','photogrammetry'):
                cameragroups.prepare(root,record);m=sfm.extract(root,record)
                require(m.num_reg_images()>=6,'insufficient registered views')
                if not(root/'alignment.json').is_file():dense.align(root)
            if cmd in ('dense','photogrammetry'):
                from pipeline_params import DEPTH
                dense.run(root,**DEPTH)
        if cmd=='semantic':
            import semantic
            with gpu():semantic.predict(root)
        if cmd=='grid':
            import observation
            observation.survey(observation.Scene(root,semantic=False))
        if cmd=='objects':
            import observation,votes,builders
            q=observation.Scene(root);d,p=votes.fuse(q);votes.water(q,p)
            f=builders.build(q);builders.geometry(q,f)
        log(cmd,'complete',root)
if __name__=='__main__':run(*sys.argv[1:])
