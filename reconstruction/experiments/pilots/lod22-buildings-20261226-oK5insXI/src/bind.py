"""Create a fixed, development-only binding. Never enumerate or read the reserve or test image directories."""
from foundation import *
FILES=('job.json','plan.json','plan.npz','buildings.json','buildings.npz','original.npz','delivered_ground.npz',
       'terrain_input.npz','views.npz','wall_samples.npz','roof_trials.json','roof_split.npz','lowrise_screen.json',
       'profiles.json','complete.json')
def run(conf):
    need(__debug__ and Path.cwd().resolve().is_relative_to(ROOT),'independent case required')
    need(not Path('job.json').exists(),'bind requires empty directory')
    g=src(conf['coarse']);k=conf['target'];j=load(g/'job.json');seal={}
    def sign(path,expected=None):
        path=Path(path);q=digest(path)
        if expected is not None: need(q==expected,('input changed',path))
        seal[str(path.relative_to(P))]=q;return path
    def check(s):return sign(src(s),j['files'][s])
    build=load(g.parent/'build.json');s=j['id']
    need(j['lock_sha256']==conf['job_lock']==build['lock_sha256'],'coarse job lock')
    for key in ('profiles.py','scene.py','smoke.py','readback.py','geomcheck.py','radio.py','pack.py'):
        q=CORE/key
        need(digest(q)==build['sources']['auto/'+key],'source drift '+key)
    for fn in FILES:
        if (g/fn).is_file():shutil.copyfile(sign(g/fn),fn)
    sign(g/'model.blend',load('complete.json')['blender']['sha256'])
    for name in ('readback.json','readback.npz','readlayers.json','native_qa.json','shells.npz','split_decisions.json'):sign(g/name)
    for name in ['inventory.json','domain.json','grid.npz','land.npz','plane.npz']:check(j['base'][name])
    check(j['cloud']);check(j['geometry'])
    need(all(row['role']=='modeling' for row in j['frames']),'frame contamination')
    from scene import data,fused_cloud
    inv=data(s)[5][k];need(inv['cls']=='building' and inv['status']!='candidate',k)
    b=load('buildings.json')[k]
    need('wall'in b and 'roof'in b and k+'.roof' in load('plan.json')['objects'],'requires building shell')
    roof=sh.from_geojson(b['roof']);wall=sh.from_geojson(b['wall']);orig=sh.from_geojson(inv['polygon'])
    ref=load('roof_trials.json').get(k,{});z0=ref.get('baseline',inv['top'])
    if conf.get('reference'):
        a=src(conf['reference']);v=load(sign(a/'views.json'));sub=v['subject']
        need(k==sub['id'] and orig.equals_exact(sh.from_geojson(sub['polygon']),1.e-4,normalize=True),'reference identity')
        need(abs(z0-sub['top'])<1e-4,'height binding')
        q=np.load(sign(a/'final/mesh.npz'));np.savez_compressed('legacy.npz',v=q['v'],f=q['f'])
    X=fused_cloud(s)[0];region=sh.contains_xy(roof.buffer(1.5),*X[:,:2].T)
    N=0;A=np.load('roof_split.npz')
    if k+'_U' in A:
        import profiles as pr
        U,N=pr.sample(k)
        need(np.array_equal(U[:N],A[k+'_U']) and np.array_equal(fold(U[:N])==0,A[k+'_test']),'coarse split binding')
    else:
        U=np.empty((0,3))
    np.savez('samples.npz',U=U,N=N,fold=fold(U),raw=X[region].astype('f'),ids=np.flatnonzero(region),z0=z0,base=b['base'])
    case=dict(**conf,site=s,source='development',roof=b['roof'],wall=b['wall'],original=inv['polygon'],area=roof.area,
              outline_shift=roof.hausdorff_distance(orig),z0=z0,base=b['base'],N=N,n=len(U),local_offset=j['offset'],version=1)
    save('case.json',case);save('binding.json',seal)
    print(s,k,'base',b['base'],'z0',z0,'N',N,'extra',len(U)-N,'raw',region.sum(),'fold',np.bincount(fold(U)),'area',roof.area)
if __name__=='__main__':run(load(sys.argv[1]))
