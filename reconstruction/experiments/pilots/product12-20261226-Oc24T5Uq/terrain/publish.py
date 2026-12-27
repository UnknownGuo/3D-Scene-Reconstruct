"""Publish a complete validated candidate with per-site ready flags; never mutate older inodes."""
from sources import *
from sampler import Terrain
import shutil
def verify(s,d):
    ready=load(d/'out'/s/'ready.json')
    md=load(d/'qa'/(s+'.json'))
    assert sha(d/'out'/s/'Terrain.npz')==md['sha256']==ready['sha256']
    c=md['checks']
    assert c['internal_open_edges']==c['non_manifold_edges']==c['duplicate_direction']==0
    assert c['euler']==1
    v=Terrain(s,d/'out')
    assert v.version==md['sha256']
    return v
def compare(s,d):
    x=verify(s,d);y=verify(s,O/'candidate')
    p=np.array([v['xyz']for v in load(P/'objects/wheel_priors.json')[s].values()]).reshape(-1,3)[:,:2]
    delta=abs(x(p)-y(p))
    assert delta.max(initial=0)<1e-6
    b=abs(x.z-y.z).max(2)
    return dict(sha256=x.version,wheel_points=len(p),wheel_max_change_m=delta.max(initial=0),changed_cells=int((b>.0001).sum()),max_delta_m=b.max())
def install(f):
    src=D/f;dst=O/f
    dst.parent.mkdir(parents=True,exist_ok=True);temp=dst.with_suffix('.atomic')
    shutil.copyfile(src,temp);temp.replace(dst)
if __name__=='__main__':
    D=O/'release3';sites=os.environ['SITES'].split()
    records={s:compare(s,D) for s in sites}
    print(records)
    dump(D/'qa/release.json',records)
    for s in sites:
        ready=Path('out')/s/'ready.json'
        (O/ready).unlink(missing_ok=True)
        for p in [Path('out')/s/'Terrain.npz',Path('sample')/(s+'.npz'),Path('qa')/(s+'.json'),Path('qa')/(s+'.npz'),ready]:install(p)
        verify(s,O)
    for f in ['air.json','air_rows.npz','release.json']:install(Path('qa')/f)
