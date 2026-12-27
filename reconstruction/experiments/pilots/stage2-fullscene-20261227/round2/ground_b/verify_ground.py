"""Independent replay and consumer verification. Does not link an original inode."""
from ground import HERE, P, PRIOR, FROZEN, Path, os, sys, np, sha, load, require, json
from rtmodel import readmesh, digest
import shutil, subprocess, tempfile

FORK=PRIOR.parent/'fork_ground.py'

def check_fork(root,site):
    original=FROZEN/site/'stage2/rt';candidate=root/site; audit=load(candidate/'audit.json')
    require(audit['terrain_qa']=='pass' and sha(candidate/'Terrain.npz')==audit['candidate_sha256'],'unapproved payload')
    with tempfile.TemporaryDirectory(dir=HERE/'tmp',prefix='consumer_') as scratch:
        copy=Path(scratch)/'copy'; target=Path(scratch)/'output'
        # Stock fork_ground uses os.link on every nonterrain file. Copy bytes to
        # a private source first; in particular no original link counts are changed.
        shutil.copytree(original,copy/'rt',copy_function=shutil.copyfile)
        for file in (copy/'rt').rglob('*'):
            if file.is_file():
                old=original/file.relative_to(copy/'rt')
                require(file.stat().st_nlink==1 and not file.samefile(old) and file.stat().st_size==old.stat().st_size,'shared source inode')
        require(sha(copy/'rt/manifest.json')==sha(original/'manifest.json')==audit['manifest_sha256'],'source changed')
        subprocess.run([os.environ['V'],'-B',str(FORK),str(copy),str(candidate),str(target)],check=True)
        rt=target/'rt';md=load(rt/'manifest.json'); topo=rt/'topology';v,f=readmesh(topo/'Terrain.ply')
        require(md['entities']['Terrain']['source_hash']==audit['candidate_sha256'] and
                md['ground_candidate_audit_sha256']==sha(candidate/'audit.json')==sha(target/'terrain_audit.json'),'rebinding')
        require(sha(rt/'faces.bin')==md['face_hash'] and sha(topo/'surface.npz')==md['terrain_index_sha256'],'bad exports')
        require(digest(v)==md['terrain']['xyz_sha256'] and digest(f)==md['terrain']['tri_sha256'],'bad PLY')
        with np.load(candidate/'Terrain.npz') as a,np.load(topo/'surface.npz') as b:
            require(np.array_equal(v,a['v'].astype('f4')) and np.array_equal(f,a['f']),'candidate vertices or faces changed')
            for field,tag in [('material','mat'),('evidence','evidence'),('groups','groups')]:
                require(np.array_equal(b[field],a[tag]),'lost labels '+field)
        terrain_shapes=0
        for obj in md['objects']:
            if obj['kind']=='terrain':terrain_shapes+=1;continue
            p=obj['mesh'];require((rt/p).samefile(copy/'rt'/p) and not (rt/p).samefile(original/p),'nonprivate link')
        return dict(fork_sha256=sha(FORK),site=site,terrain_sha256=audit['candidate_sha256'],independent_copy=True,
                    topology_equal=True,labels_equal=True,vertices=len(v),faces=len(f),terrain_shapes=terrain_shapes,
                    total_shapes=md['object_count'],manifest_sha256=sha(rt/'manifest.json'),xml_sha256=sha(rt/'scene.xml'))

def replay(a,b):
    def hashes(d):
        paths=sorted(d.rglob('*'));require(not any(p.is_symlink() for p in paths),'replay symlinks')
        return {str(p.relative_to(d)):sha(p) for p in paths if p.is_file()}
    x=hashes(a);y=hashes(b)
    require(x==y and {'Terrain.npz','audit.json'}<=set(x),('different replay contents',a,b,sorted(set(x)^set(y)),[k for k in x if x[k]!=y.get(k)]))
    require(all(not (a/k).samefile(b/k) for k in x),'same inode replay')
    return x

if __name__=='__main__':
    from produce import save
    mode,src,path,*rest=sys.argv[1:];root=Path(src).resolve();record=Path(path).resolve()
    require(HERE in root.parents and HERE in record.parents and not record.exists(),'invalid output')
    require(mode in ('fork','replay'),'choose fork or replay')
    if mode=='replay':other=Path(rest.pop(0)).resolve();require(HERE in other.parents,'unexpected replay root')
    available=os.environ['SITES'].split(); sites=rest or available;require(set(sites)<=set(available),'unknown inputs')
    rows={}
    for s in sites:
        require(s not in rows,'duplicate input')
        if mode=='fork':rows[s]=check_fork(root,s)
        else:
            hashes=replay(root/s,other/s);a=load(root/s/'audit.json')
            require(a['terrain_qa']=='pass' and hashes['Terrain.npz']==a['candidate_sha256'] and
                    all(hashes[k]==h for k,h in a['files'].items()),'unbound payload')
            require(all(sha(HERE/k)==h for k,h in a['source_hashes'].items()),'code drift')
            rows[s]=hashes
        print('VERIFIED',mode,s,flush=True)
    save(record,dict(mode=mode,sites=rows,full_roster=set(rows)==set(available)))
