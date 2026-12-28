"""Audit an interrupted stereo computation. Quarantine only incomplete files from this batch, retain originals."""
from coreio import *
from scene_pipeline.calibration import checked_depth
from lock_scene import mutable
from PIL import Image
def one(path,shape,c):
    size=path.stat().st_size
    if not size:raise ValueError('zero bytes')
    w,h=shape
    with path.open('rb')as f:
        start = map_payload_offset(f, w, h, c)
        require(start+w*h*c*4==size,'length')
        try:hole=os.lseek(f.fileno(),0,os.SEEK_HOLE)
        except OSError:hole=size
        require(hole==size,'unwritten sector')
    q=np.memmap(path,dtype='<f4',offset=start,mode='r',shape=(c,w*h))
    require(np.isfinite(q).all(),'non-finite')
    return q
def pair(left,right,shape):
    z=one(left,shape,1)[0]
    n=one(right,shape,3)
    p=z>0
    require(np.any(p),'no positive samples')
    length=np.einsum('ij,ij->j',n,n)
    error=int(((abs(length-1.)>.01)&p).sum())
    require(not error,'non-unit normals at positive depth '+str(error))
    return dict(positive=int(p.sum()),total=len(z),z=sha(left),normal=sha(right))
def paths(folder,n,mode):
    return [folder/k/(n+'.'+mode+'.bin')for k in ['depth_maps','normal_maps']]
def inspect(root,label):
    with exclusive(root,'dense'):
        mutable(root)
        require(not (root/'depth.json').exists() and not (root/'fusion.json').exists(),'no recovery of completed results')
        require(re.fullmatch('[A-Za-z0-9_-]+',label),'identifier')
        location=root/'restart'/label
        require(not location.exists(),'fresh receipt requested');location.mkdir(parents=True)
        d=root/'mvs';folder=d/'stereo';spec=load(root/'dense_plan.json')
        require(spec['binary']==sha(COL)and spec['alignment']==sha(root/'alignment.json'),'upstream mismatch')
        names=spec['images'];meta=load(root/'undistorted.json')['images']
        require(names==sorted(meta)and len(names)==len(set(names)),'invalid camera list')
        shapes={}
        for n in names:
            require(n==Path(n).name,'path in image name')
            with Image.open(d/'images'/n)as im:shapes[n]=im.size
        ticket=dict(time=stamp(),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),input=sha(root/'dense_plan.json'),audit=sha(__file__))
        save(location/'start.json',ticket)
        info={}
        for mode in ['geometric','photometric']:
            found=set()
            for k in ['depth_maps','normal_maps']:
                found|={p.name for p in (folder/k).glob('*.'+mode+'.bin')}
            require(found<={n+'.'+mode+'.bin'for n in names},'foreign file')
            good={};bad={};missing=[]
            for i,n in enumerate(names):
                files=paths(folder,n,mode)
                if not any(f.exists()for f in files):missing.append(n);continue
                require(not any(f.is_symlink()for f in files),'linked depth map')
                try:
                    require(all(f.is_file()for f in files),'incomplete pair')
                    good[n]=pair(*files,shapes[n])
                except ValueError as e:
                    bad[n]=dict(reason=str(e),hashes={str(f.relative_to(folder)):sha(f)for f in files if f.is_file()})
                if i%100==0 or n in bad:log(mode,i+1,len(good),len(bad),len(missing),n,bad.get(n,{}).get('reason',''))
            require(len(good)+len(bad)+len(missing)==len(names),'accounting')
            info[mode]=dict(ok=good,invalid=bad,absent=missing)
            save(location/(mode+'.json'),info[mode])
            log(mode,'valid / invalid / missing',len(good),len(bad),len(missing))
        save(location/'verified.json',dict(start=sha(location/'start.json'),stages={k:sha(location/(k+'.json'))for k in info},time=stamp()))
def quarantine(root,label):
    with exclusive(root,'dense'):
        mutable(root)
        require(not (root/'depth.json').exists() and not (root/'fusion.json').exists(),'complete stage')
        base=root/'restart'/label
        require(base.resolve().parent==root/'restart','location')
        ok=load(base/'verified.json');first=load(base/'start.json')
        require(ok['start']==sha(base/'start.json') and first['input']==sha(root/'dense_plan.json') and first['audit']==sha(__file__),'changed plan')
        changes={}
        for k,h in ok['stages'].items():
            path=base/(k+'.json');require(sha(path)==h,'changed audit')
            t=load(path)
            if k=='photometric':
                require(not (t['invalid']or t['absent']),'photometric dependency not complete')
            for n,v in t['invalid'].items():
                require(v['reason']in ('zero bytes','length','dimensions','unwritten sector','incomplete pair'),'requires manual investigation')
                require(n in load(root/'dense_plan.json')['images'],'invalid input')
                for f in paths(root/'mvs/stereo',n,k):
                    entry=str(f.relative_to(root/'mvs/stereo'))
                    if entry not in v['hashes']:continue
                    changes[entry]=v['hashes'][entry]
        moved=[]
        for entry,h in changes.items():
            f=root/'mvs/stereo'/entry;target=base/'incomplete'/entry
            target.parent.mkdir(exist_ok=True,parents=True)
            require(f.is_file() and not f.is_symlink()and sha(f)==h and not target.exists(),'previous check changed')
            f.rename(target)
            require(target.is_file()and sha(target)==h,'not preserved')
            moved.append(entry)
        save(base/'retained.json',dict(moved=moved,time=stamp(),plan=ok))
        log('quarantined',len(moved))
def post(root,label):
    base=root/'restart'/label
    require(base.resolve() == base and base.parent == root / "restart", "invalid audit directory")
    verified = load(base / "verified.json")
    first = load(base / "start.json")
    require(verified.get("start") == sha(base / "start.json")
            and first.get("input") == sha(root / "dense_plan.json")
            and first.get("audit") == sha(__file__), "changed recovery ticket")
    require(sha(base/'geometric.json') == verified['stages']['geometric'], 'changed recovery audit')
    current = checked_depth(root)['frames']
    prior=load(base/'geometric.json')
    # A frame belongs to exactly one original class. Count each final
    # observation once, independently of the order in which jobs finished.
    expected = [*prior['ok'], *prior['invalid'], *prior['absent']]
    require(expected, 'empty recovery audit')
    planned = load(root/'dense_plan.json')['images']
    require(len(planned) == len(set(planned)) and set(planned) == set(expected),
            'changed recovery frame set')
    indexed = frame_index(current, expected, 'recovery depth')
    reuse=0;changes=[]
    for k in indexed.values():
        name=k['name']
        require(name == Path(name).name, "invalid recovery frame")
        for path, field in zip(paths(root / "mvs/stereo", name, "geometric"), ("z_sha", "n_sha")):
            require(path.is_file() and path.resolve() == path and sha(path) == k.get(field),
                    "missing or changed recovered observation")
        if name in prior['ok']:
            original=prior['ok'][name]
            if (k['z_sha'],k['n_sha'])==(original['z'],original['normal']):reuse+=1
            else:changes.append(name)
    data=dict(total=len(current),saved=len(prior['ok']),empty=len(prior['invalid']),absent=len(prior['absent']),reused=reuse,recomputed=len(current)-reuse,changed=changes)
    require(data['total']==data['saved']+data['absent']+data['empty'],'missing final observations')
    save(base/'continuity.json',data);log(str(data)[:380])
if __name__=='__main__':
    action,site,batch,tag=sys.argv[1:];root=path_for(site,batch)
    require(re.fullmatch('[A-Za-z0-9_-]+',tag),'unsafe label')
    {'scan':inspect,'retain':quarantine,'confirm':post}[action](root,tag)
