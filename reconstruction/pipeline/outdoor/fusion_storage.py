"""Read-only NVMe working set for a dense survey. Never copy unregistered photos."""
from coreio import *
from scene_pipeline.calibration import checked_depth, fusion_selection, verify_calibration
import shutil


def staging(root, name):
    require(re.fullmatch('[a-zA-Z0-9_-]+',name), 'stage name')
    base=Path(os.environ.get('RECON_MVS_CACHE',Path.home()/'.cache'/'outdoor-mvs')).expanduser()
    key='-'.join((root.parent.name,root.name,name))
    path=base/key
    require(path.resolve()==path,'symbolic cache path')
    return path


def manifest(root):
    model=root/'mvs'
    images=load(root/'undistorted.json')['images']
    train=load(root/'source.json')
    require(fingerprint(train['files'])==train['digest'],'input drift')
    allowed={t['name'] for t in train['files'] if t['role']=='model'}
    spec=load(root/'dense_plan.json')
    names=spec['images']
    verify_calibration(root)
    frames=checked_depth(root)['frames']
    frame_index(frames, names, 'fusion depth')
    require(sorted(images)==names and set(names)<=allowed,'wrong source set')
    require(len(allowed)>=len(names)>0 and train['digest']==spec['source'],'unbound inputs')
    files={'stereo/fusion.cfg': fusion_selection(model, names)}
    for f in sorted((model/'sparse').glob('*.bin')):
        files[str(f.relative_to(model))]=sha(f)
    require('sparse/images.bin'in files and 'sparse/cameras.bin'in files,'missing sparse reconstruction')
    for item in frames:
        n=item['name']
        require(n==Path(n).name,'unsafe image name')
        files['images/'+n]=images[n]
        files['stereo/depth_maps/'+n+'.geometric.bin']=item['z_sha']
        files['stereo/normal_maps/'+n+'.geometric.bin']=item['n_sha']
    require(all((model/p).is_file() and (model/p).resolve()==model/p for p in files),
            'missing or linked input')
    return dict(root=str(root),undistorted=sha(root / "undistorted.json"),dense=sha(root/'dense_plan.json'),depth=sha(root/'depth.json'),files=files,frames=len(names))


def stage(root,label):
    dst=staging(root,label)
    with exclusive(dst,'stage'):
        index=manifest(root)
        record=dst/'inputs.json'
        if record.exists():
            require(index==load(record),'existing cache points to other files')
        else:
            require(not any(f.name!='.stage.lock' for f in dst.iterdir()),'unexpected cache contents')
            save(record,index)
        require(not (dst/'ready.json').exists(),'working set already complete')
        files=index['files']
        source=root/'mvs'
        drive=shutil.disk_usage(dst)
        total=sum((source/p).stat().st_size for p in files)
        require(drive.free>total+16*(1<<30),'insufficient spare working space')
        log('staging',len(files),'files',total,'bytes',dst)
        for j,(p,digest) in enumerate(sorted(files.items())):
            orig=source/p
            out=dst/'mvs'/p
            require(out.resolve()==out,'symbolic destination')
            out.parent.mkdir(exist_ok=True,parents=True)
            if not out.exists():
                tmp=out.with_suffix(out.suffix+'.part')
                require(not tmp.is_symlink(),'symbolic partial file')
                shutil.copyfile(orig,tmp)
                require(sha(tmp)==digest,'bad cache copy '+p)
                tmp.replace(out)
            else:
                require(sha(out)==digest,'cache file has changed')
            if j%300==0:
                log('verified',j+1,'of',len(files),p)
        require(manifest(root)==index,'change while staging')
        save(dst/'ready.json',dict(index=sha(record),size=total,n=len(files),time=stamp()))
        log('verified all',len(files),total)


def check_files(model, files, *, exact=False):
    """COLMAP also discovers auxiliary files. Staging must contain only the declared set."""
    require(model.is_dir() and model.resolve() == model, 'unsafe working set')
    if exact:
        entries = list(model.rglob('*'))
        require(all(not p.is_symlink() and (p.is_file() or p.is_dir()) for p in entries),
                'unsafe cache member')
        actual = {str(p.relative_to(model)) for p in entries if p.is_file()}
        require(actual == files.keys(), 'different working set members')
    total = 0
    for relative, expected in files.items():
        path = model / relative
        require(path.is_relative_to(model) and path.resolve() == path and path.is_file(),
                'missing or linked fusion input ' + relative)
        require(sha(path) == expected, 'changed fusion input ' + relative)
        total += path.stat().st_size
    return total


def ready(root,label):
    path=staging(root,label)
    receipt, index = path/'ready.json', path/'inputs.json'
    require(all(f.is_file() and not f.is_symlink() for f in (receipt, index)),
            'missing or linked working set receipt')
    done, table = load(receipt), load(index)
    require(done['index'] == sha(index) and table == manifest(root), 'stale working set')
    total = check_files(path/'mvs', table['files'], exact=True)
    require(type(done.get('n')) is int and done['n'] == len(table['files'])
            and type(done.get('size')) is int and done['size'] == total,
            'working set accounting mismatch')
    return path


if __name__=='__main__':
    stage(path_for(*sys.argv[1:3]),sys.argv[3])
