"""Read-only NVMe working set for a dense survey. Never copy unregistered photos."""
from coreio import *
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
    frames=load(root/'depth.json')['frames']
    require(sorted(images)==names==[r['name'] for r in frames] and set(names)<=allowed,'wrong source set')
    require(len(allowed)>=len(names)>0 and train['digest']==spec['source'],'unbound inputs')
    files={}
    for f in sorted((model/'sparse').glob('*.bin'))+[model/'stereo/fusion.cfg']:
        files[str(f.relative_to(model))]=sha(f)
    require('sparse/images.bin'in files and 'sparse/cameras.bin'in files,'missing sparse reconstruction')
    table=(model/'stereo/fusion.cfg').read_text().splitlines()
    require(sorted(table)==names,'different frame selection')
    for item in frames:
        n=item['name']
        require(n==Path(n).name,'unsafe image name')
        files['images/'+n]=images[n]
        files['stereo/depth_maps/'+n+'.geometric.bin']=item['z_sha']
        files['stereo/normal_maps/'+n+'.geometric.bin']=item['n_sha']
    require(all((model/p).is_file() and not (model/p).is_symlink()for p in files),'missing input')
    return dict(root=str(root),dense=sha(root/'dense_plan.json'),depth=sha(root/'depth.json'),files=files,frames=len(names))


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


def ready(root,label):
    path=staging(root,label)
    require(load(path/'ready.json')['index']==sha(path/'inputs.json') and
            load(path/'inputs.json')==manifest(root),'stale working set')
    return path


if __name__=='__main__':
    stage(path_for(*sys.argv[1:3]),sys.argv[3])
