"""Compare identical fusion invocations, including every coordinate, normal, colour and support list."""
from coreio import *
from plyfile import PlyData
from fusion_storage import ready


def binary(build):
    require(re.fullmatch(r'[a-zA-Z0-9_-]+',build),'build name')
    folder=X/'native'/('fusion-'+build)
    m=load(folder/'verified.json')
    program=folder/'colmap'
    require(m['binary']==sha(COL) and m['program']==sha(program),'binary changed')
    require(all(sha(p)==h for p,h in m['inputs'].items()),'code changed')
    return program


def invoke(engine, model, dest, path):
    require(not dest.exists() and not path.exists(),'preserve trial')
    flags=['stereo_fusion','--workspace_path',model,'--input_type','geometric','--output_path',dest,
           '--StereoFusion.num_threads',6,'--StereoFusion.use_cache',1,'--StereoFusion.cache_size',6]
    cmd=safe_run([engine,*flags],path,env())
    text=path.read_text(errors='replace')
    require(('Read-only file-backed depth' in text)==(engine!=COL),'which driver ran')
    require('Ignoring image' not in text,'missing input')
    require('Starting fusion with 1 threads' in text,'fusion order')
    names=(model/'stereo/fusion.cfg').read_text().splitlines()
    require(text.count('Fusing image [')==len(names),'not all views processed')
    a=PlyData.read(dest)['vertex']
    require(a.count>0 and all(np.isfinite(a[k]).all() for k in ['x','y','z','nx','ny','nz']),'invalid fusion')
    vis=Path(str(dest)+'.vis')
    require(vis.is_file() and vis.stat().st_size>0,'missing visibility')
    info=dict(points=a.count,cloud=sha(dest),visibility=sha(vis),cameras=len(names))
    log(engine.name,info)
    return cmd,info


def probe(site,batch,build,name,mode,count):
    root=path_for(site,batch)
    require(re.fullmatch(r'[a-zA-Z0-9_-]+',name),'name')
    target=X/'checks'/site/name
    engine=binary(build)
    model=root/'mvs' if mode=='direct' else ready(root,mode)/'mvs'
    available=(model/'stereo/fusion.cfg').read_text().splitlines()
    require(sorted(available)==load(root/'dense_plan.json')['images'],'model list')
    require(set(available)<={r['name']for r in load(root/'source.json')['files']if r['role']=='model'},'wrong role')
    target.mkdir(parents=True,exist_ok=False)
    if count:
        require(8<=count<=len(available),'limit')
        local=target/'mvs'
        (local/'stereo').mkdir(parents=True)
        for d in ['sparse','images','stereo/depth_maps','stereo/normal_maps']:
            (local/d).symlink_to(model/d)
        (local/'stereo/fusion.cfg').write_text('\n'.join(available[:count])+'\n')
        model=local
    runs={}
    for key,program in [('original',COL),('mapped',engine)]:
        cmd,info=invoke(program,model,target/(key+'.ply'),target/(key+'.log'))
        runs[key]=dict(command=cmd,binary=sha(program),output=info)
    same=runs['original']['output']==runs['mapped']['output']
    record=dict(identical=same,tests=runs,source=sha(root/'depth.json'),config=sha(model/'stereo/fusion.cfg'),
                model=site,scope='whole registered set' if not count else 'training subset only',
                executed=stamp(),code=sha(__file__))
    save(target/'comparison.json',record)
    require(same,'not bit-identical')
    log('bit-identical',site,info['cameras'],info['points'])


if __name__=='__main__':
    probe(*sys.argv[1:6],int(sys.argv[6]))
