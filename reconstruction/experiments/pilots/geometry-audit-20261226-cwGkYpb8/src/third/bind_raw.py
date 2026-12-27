"""Bind each frozen scene once and enumerate every structural record, including negative controls."""
from foundation import *
from bind import FILES
from collections import Counter

W=Path(os.environ['W'])
def verify_registration(g,j,cfg,root):
    import hashlib
    by={q['name']:q for q in j['frames']}
    need(len(by)==len(j['frames']) and all(q['role']=='modeling' for q in by.values()),'untrusted frames')
    m=load(root/'source.json');d=load(W/'meta/stage3'/cfg['catalog'])
    need(digest(W/'meta/stage3'/cfg['catalog'])==cfg['catalog_sha256']==m['catalog_sha256'],'changed roster')
    need(m['digest']==hashlib.sha256(json.dumps(m['files'],sort_keys=True).encode()).hexdigest(),'roster drift')
    need(all(a['role']=='model' for a in m['files']) and {(a['rel_path'],a['sha256']) for a in m['files']}=={(a['rel_path'],a['sha256']) for a in d['rows'] if a['role']=='model'},'unexpected input')
    need(set(by)<={a['name'] for a in m['files']} and set(by)==set(load(root/'undistorted.json')['images']),'camera roster')
    dh={a['name']:a['z_sha'] for a in load(root/'depth.json')['frames']}
    need(all(dh[n]==j['files'][q['depth']]for n,q in by.items()),'unbound map')
    return dict(origin=m['digest'],frames=len(by),modeling_only=True,raw_scope=m['scope'],catalog_sha256=m['catalog_sha256'])
def scene_bind(cfg):
    site=cfg['key'];p=W/'products/phase3'/site
    g=p/'coarse'/site;root=W/'survey'/site/cfg['run']
    need(Path.cwd()==p/'detail'/site and not Path('job.json').exists(),'fresh output only')
    need(load(g.parent/'COMPLETE.json')['upstream_and_code_unchanged'],'coarse incomplete')
    b=load(g.parent/'build.json');j=load(g/'job.json')
    need(b['lock_sha256']==j['lock_sha256']==digest(g.parent/'input.lock.json'),'wrong input lock')
    site=j['id'];need(site==g.name==Path.cwd().name,'wrong scene')
    for k in CORE.glob('*.py'):
        need(digest(k)==b['sources']['auto/'+k.name],'changed source '+k.name)
    signed={}
    def sign(q,expect=None):
        q=q.resolve();h=digest(q)
        if expect is not None:need(h==expect,'modified frozen component '+str(q))
        signed[str(q.relative_to(P))]=h
    for name in FILES:
        if (g/name).is_file():sign(g/name);shutil.copyfile(g/name,name)
    sign(g/'model.blend',load('complete.json')['blender']['sha256'])
    for name in ['readback.json','readlayers.json','readback.npz','native_qa.json','split_decisions.json','shells.npz']:sign(g/name)
    for q in [j['base'][x]for x in ['inventory.json','domain.json','grid.npz','land.npz','plane.npz']]+[j['cloud'],j['geometry']]:
        sign(src(q),j['files'][q])
    for path,h in j['files'].items():sign(src(path),h)
    reg=verify_registration(g,j,cfg,root)
    save('scene.json',dict(coarse=str(g.relative_to(P)),site=site,lock=j['lock_sha256'],binding=reg,survey=str(root.relative_to(P))))
    save('binding.json',signed)
    print('BOUND',site,reg,flush=True)
def supplement(P,Z,base,top):
    # Same 0.25 m geometry bins used by profiles.sample, including sufficiently populated lower bins.
    # Never retroactively relabel this second route as an old holdout.
    z=Z[(Z[:,2]>base+1.65)&(Z[:,2]<top+1.50)&sh.contains_xy(P.buffer(-.19),*Z[:,:2].T)]
    if not len(z):return np.empty((0,3)),0
    def reduce(a):
        if not len(a):return np.empty((0,3)),np.empty(0,int)
        b=np.floor(a[:,:2]*4).astype('i8');order=np.lexsort((a[:,2],b[:,1],b[:,0]))
        b=b[order];start=np.r_[0,np.flatnonzero(np.any(np.diff(b,axis=0)!=0,axis=1))+1]
        n=np.diff(np.r_[start,len(b)])
        return a[order[start+(n-1)//2]],n
    U,_=reduce(z[z[:,2]>top-1.85]);L,n=reduce(z)
    idx=lambda a:np.floor(a[:,:2]*4).astype('i8')@[1,1000000]
    return np.vstack([U,L[(n>=2)&~np.isin(idx(L),idx(U))]]),len(U)
def collect():
    import profiles as pr
    from scene import data
    conf=load('scene.json');s=conf['site'];b=load('buildings.json');r=load('roof_trials.json')
    inv={k:u for k,u in data(s)[5].items()if u['cls']=='building'}
    need(set(r)==set(inv),'building ledger differs')
    directory=Path('objects');directory.mkdir(exist_ok=True)
    pilots={};items={}
    if inv:X,tr,split=pr.dataset()
    for k,u in sorted(inv.items()):
        stat=u['status'];d=b.get(k,{});r0=r[k]
        kind='suspect'if stat=='candidate' else ('canopy'if d.get('profile')=='canopy'else 'building')
        known=k+'_U'in split
        p=sh.from_geojson(d.get('roof',u['polygon']))
        bb=np.array(p.bounds).reshape(2,2);q=(bb[1]+bb[0])*.5
        base=d.get('base',u['bottom']);z0=r0['baseline']
        if known:
            U,N=pr.sample(k);need(np.array_equal(U[:N],split[k+'_U']) and np.array_equal(fold(U[:N])==0,split[k+'_test']),'frozen points changed')
        else:
            ids=tr.query_ball_point(q,np.linalg.norm(bb[1]-q)+.05)
            U,N=supplement(p,X[ids],base,z0)
        c=dict(site=s,coarse=conf['coarse'],target=k,category=kind,registered=known,
            status=stat,clipped=bool(u.get('clipped')),pilot=pilots.get((s,k)),base=base,z0=z0,
            roof=sh.to_geojson(p),wall=d.get('wall'),area=p.area,N=N,n=len(U),covered=N*.0625/max(p.area,.001),
            old_profile=d.get('profile','none'),old_status=d.get('status','none'),initial_screen=r0.get('screen',[]))
        pth=directory/k;pth.mkdir(exist_ok=True);save(pth/'case.json',c)
        np.savez_compressed(pth/'samples.npz',U=U,N=N,fold=fold(U))
        items[k]=c
    save('inventory.json',items)
    print('INVENTORY',s,len(items),Counter(q['category']for q in items.values()),'frozen split',sum(q['registered']for q in items.values()),flush=True)
if __name__=='__main__':
    scene_bind(load(W/'meta/stage3'/(sys.argv[1]+'.json')))
    collect()
