"""Compare identical fusion invocations, including every coordinate, normal, colour and support list."""
from coreio import *
from plyfile import PlyData
from fusion_storage import ready, manifest, check_files
from scene_pipeline.receipts import successful


def identity(root, count):
    """Bind a full comparison or the exact ordered prefix used for a pilot.

    The lower bound on pilot size is the existing fusion probe requirement.
    """
    index = manifest(root)
    cfg = root / "mvs/stereo/fusion.cfg"
    names = cfg.read_text().splitlines()
    require(type(count) is int and (count == 0 or 8 <= count <= len(names)),
            "invalid comparison size")
    if count:
        selected = names[:count]
        config = hashlib.sha256(("".join(n + "\n" for n in selected)).encode()).hexdigest()
    else:
        selected = names
        config = sha(cfg)
    return dict(
        model=root.parent.name,
        scope="training subset only" if count else "whole registered set",
        source=index["depth"], config=config,
        binding=dict(batch=root.name, inputs=fingerprint(index), plan=index["dense"],
                     driver=sha(__file__), frames=selected, limit=count),
    )



def binary(build):
    require(re.fullmatch(r'[a-zA-Z0-9_-]+',build),'build name')
    folder=X/'native'/('fusion-'+build)
    m=load(folder/'verified.json')
    program=folder/'colmap'
    require(m['binary']==sha(COL) and m['program']==sha(program),'binary changed')
    require(all(sha(p)==h for p,h in m['inputs'].items()),'code changed')
    return program


def fusion_command(engine, model, dest):
    """Preserve COLMAP's validated cached fusion profile and processing order."""
    return [
        str(engine), "stereo_fusion", "--workspace_path", str(model), "--input_type", "geometric",
        "--output_path", str(dest), "--StereoFusion.num_threads", "6",
        "--StereoFusion.use_cache", "1", "--StereoFusion.cache_size", "6",
    ]


def verify_run(run, engine, model, output, cameras):
    require(isinstance(run, dict) and run.get("binary") == sha(engine), "driver changed")
    cmd = run.get("command")
    require(successful(cmd) and cmd.get("cmd") == fusion_command(engine, model, output),
            "unexpected fusion command")
    info = run.get("output")
    require(isinstance(info, dict) and type(info.get("points")) is int and info["points"] > 0
            and type(info.get("cameras")) is int and info["cameras"] == cameras,
            "invalid fusion totals")
    for key, path in (("cloud", output), ("visibility", output.with_suffix(".ply.vis"))):
        require(path.is_file() and path.resolve() == path and path.stat().st_size > 0
                and sha(path) == info.get(key), "missing or changed " + key)
    require(PlyData.read(output, mmap=True)["vertex"].count == info["points"],
            "wrong point count")
    return info


def verify_input(root, mode):
    if mode == "direct":
        model = root / "mvs"
        check_files(model, manifest(root)["files"])
        return model
    return ready(root, mode) / "mvs"


def invoke(engine, model, dest, path):
    require(not dest.exists() and not path.exists(),'preserve trial')
    cmd = safe_run(fusion_command(engine, model, dest), path, env())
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
    context = identity(root, count)
    model = verify_input(root, mode)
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
    runs = {}
    drivers = {COL: sha(COL), engine: sha(engine)}
    for key,program in [('original',COL),('mapped',engine)]:
        cmd,info=invoke(program,model,target/(key+'.ply'),target/(key+'.log'))
        runs[key] = dict(command=cmd, binary=drivers[program], output=info)
        verify_run(runs[key], program, model, target / (key + ".ply"), len(context["binding"]["frames"]))
    verify_input(root, mode)
    same=runs['original']['output']==runs['mapped']['output']
    require(context == identity(root, count) and sha(model/'stereo/fusion.cfg') == context['config'],
            'comparison inputs changed')
    record = dict(identical=same, tests=runs, **context, executed=stamp(), code=sha(__file__),
                  mode=mode, label=name, build=build)
    save(target/'comparison.json',record)
    require(same,'not bit-identical')
    log('bit-identical',site,info['cameras'],info['points'])


if __name__=='__main__':
    probe(*sys.argv[1:6],int(sys.argv[6]))
