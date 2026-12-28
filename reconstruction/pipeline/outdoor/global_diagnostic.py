"""Use the same in-split connections as the rescue trial. No reference poses fed to global optimizer."""
from guided import *
import shutil
def run_diagnostic(path,origin,graph_id,variant):
    work=path/'local_recovery'
    require(all(re.fullmatch('[A-Za-z0-9_-]+',n) for n in [origin,graph_id,variant]) and len({origin,graph_id,variant})==3,'distinct versions')
    spec=load(work/origin/'plan.json');src=load(path/'source.json');m=load(path/'models.json')
    require(src['digest']==spec['source']==fingerprint(src['files']) and spec['aligned']==sha(path/'alignment.json'),'primary drift')
    require(load(work/graph_id/'input.json')['source']==sha(work/origin/'plan.json'),'wrong local feature batch')
    seq={t['name']:t for t in src['files'] if t['role']=='model'}
    master=pc.Reconstruction(path/'metric');refs={master.images[i].name:master.images[i] for i in master.reg_image_ids()}
    require(set(seq)-set(m['missing'])==set(refs),'unregistered list')
    folder=work/variant;folder.mkdir()
    data=dict(algorithm='global',program=sha(__file__),source=sha(work/origin/'plan.json'),graph=sha(work/graph_id/'input.json'),protocols=[sha(X/f) for f in ['COVERAGE.md','GAPS2.md']])
    save(folder/'input.json',data)
    result=[]
    for i,case in enumerate(spec['clusters']):
        sub='g%03d'%i
        source=work/graph_id/sub;target=folder/sub;target.mkdir()
        links=load(source/'verified.json')
        names=set(case['targets']+case['references'])
        require(names==set(p.name for p in (source/'photos').iterdir()) and all(n in seq and sha(source/'photos'/n)==seq[n]['sha256'] for n in names),'source mismatch')
        tab=source/'features.db';out=target/'features.db'
        with closing(sqlite3.connect('file:'+str(tab)+'?mode=ro&immutable=1',uri=True)) as c,closing(sqlite3.connect(out)) as dest:
            require({r[0] for r in c.execute('select name from images')}==names,'db inclusion')
            require(c.execute('select count(*) from two_view_geometries where rows>=15').fetchone()[0]==links['usable'],'match count')
            c.backup(dest)
        opts=pc.GlobalPipelineOptions();opts.num_threads=5;opts.random_seed=73
        mapper=opts.mapper
        mapper.random_seed=73;mapper.rotation_averaging.random_seed=73
        mapper.global_positioning.random_seed=73;mapper.global_positioning.use_gpu=False
        ba=mapper.bundle_adjustment
        ba.refine_focal_length=False;ba.refine_principal_point=False;ba.refine_extra_params=False;ba.ceres.use_gpu=False
        mapper.num_threads=5
        sparse=target/'sparse';sparse.mkdir()
        models=pc.global_mapping(out,source/'photos',sparse,opts)
        entries={}
        for key,rec in models.items():
            camera=refs[case['references'][0]].camera
            require(all(np.allclose(v.params,camera.params,atol=.0001) for v in rec.cameras.values()),'intrinsics changed')
            entries[str(key)]=compare_global(refs,rec,case['targets'],case['references'])
        result.append(entries)
        save(target/'models.json',entries)
    accepted=sorted({t['name'] for subset in result for v in subset.values() for t in v['observations'] if t['supported']})
    save(folder/'summary.json',dict(usable=accepted,results=result,missing=m['missing'],registered=m['registered'],main_hash=sha(path/'models.json'),input_hash=sha(folder/'input.json'),role='diagnostic position estimates only'))
    log('supported diagnostic views',len(accepted),len(m['missing']))
if __name__=='__main__':run_diagnostic(path_for(*sys.argv[1:3]),*sys.argv[3:])
