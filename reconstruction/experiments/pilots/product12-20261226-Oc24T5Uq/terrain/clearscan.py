"""Evaluate actual terrain-centre elevations against the same strict multi-view rule.
No old 0.5 m bin approximation at surface.  All depth inputs checked against study roster."""
from sources import *
from sampler import Terrain
from observations import Survey,depth
from core import location
import ctypes as ct,sys,subprocess,time
base=QA/'clear'
src=R.parent/'coarse/v2/src/sight.cpp'
digest='2a71cdf53104bfd238e03e1563808abd54da663a1f1127e3bd395f17b45ba272'
def acquire():
    assert sha(src)==digest
    path=O/'work'/('scan-'+str(os.getpid())+'.so')
    subprocess.run(['g++','-O3','-shared','-std=c++17','-fPIC',str(src),'-o',str(path)],check=True)
    fun=ct.CDLL(str(path)).score;path.unlink()
    fun.restype=None;fun.argtypes=[ct.c_int]+[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]*2
    return fun
def free(state):
    v=state.reshape(-1,4).astype('i');surface,air,mask,strong=v.T
    angles=np.take(np.array([int(i).bit_count()for i in range(256)]),mask)
    return ((air>=np.maximum(3,surface*2.5+1))&(angles>=2)&(strong>=1)).reshape(state.shape[:-1])
def task(x,n=1):
    v=np.asarray(x,order='C',dtype='f4')
    o=np.arange(len(v)+1,dtype='i4')*n
    s=np.zeros((len(v),n,4),'u2')
    return v,o,s
def scan(site,f):
    start=time.monotonic();G=Terrain(site);s=scene(site)
    rows,cols=np.indices(G.shape,dtype=np.int32)
    # A shift to absolute world metres is used only for legacy replay and to match the old float32 sampling grid.
    center=location(site) if s.ray_cap is not None else np.zeros(3)
    h=.5*(G.z[...,0].astype(float)+G.z[...,2])
    xyz=np.column_stack([G.origin[0]+(cols.ravel()+.5)*.5,G.origin[1]+(rows.ravel()+.5)*.5,h.ravel()])
    grid=task(xyz+center-[0,0,3.],7);jobs=[grid]
    roll={}
    if s.ray_cap is not None:
        with np.load(A/'checks/exact.npz')as q:
            ref=task(q['point']);orig=q['state']
        jobs.append(ref)
        with np.load(QA/'air_rows.npz')as q:
            mask=(q['v3_bin']<0)|(q['v3_bin']>=9)|q['v3_above']|np.isfinite(q['cap'])
            pos=np.c_[q['xy'][mask],q['v3_z'][mask]];r=q['r'][mask];c=q['c'][mask]
            assert np.allclose(h[r,c],pos[:,2],atol=1e-5)
        ext=task(pos+center-[0.,0.,8.],23);jobs.append(ext)
    # Reuse the model-only camera roster that the common adapter has validated,
    # avoiding reopening a multi-MB origin JSON thousands of times.
    path=P/'qa/observations'/(site+'.json')
    roster=P/'buildings/obs'/site/'cameras.json'
    if path.exists():
        report=load(path);assert report['modeling_only'] and sha(roster)==report['cameras_sha']
        frames=load(roster)
    else:frames=Survey(site).cameras()
    assert all(f0['role']=='modeling'for f0 in frames)
    for j,frame in enumerate(frames):
        D=depth(frame);hh,ww=D.shape;K=np.array(frame['K'])
        assert K[0,1]==K[1,0]==0 and np.allclose(K[2],[0.,0.,1.])
        p=np.r_[np.array(frame['R']).ravel(),np.asarray(frame['C'])+center,K[0,0],K[1,1],K[0,2],K[1,2]].astype('f8')
        for v,o,b in jobs:f(len(v),v.ctypes.data,o.ctypes.data,p.ctypes.data,ww,hh,D.ctypes.data,b.ctypes.data)
        if j%100==0:print(site,j,'/',len(frames),round(time.monotonic()-start,1),flush=True)
    if s.ray_cap is not None:
        roll['old_exact_mismatch']=int(np.count_nonzero(ref[2][:,0]!=orig))
        roll['old_exact_decision_mismatch']=int(np.count_nonzero(free(ref[2][:,0])!=free(orig)))
        np.savez_compressed(base/(site+'_local.npz'),xy=pos,r=r,c=c,scan=ext[2],delta=np.arange(23)*.5-8.,idx=np.flatnonzero(mask))
        print('old_exact_compare',roll)
    M=grid[2].reshape(*G.shape,7,4);hard=free(M[...,6,:])
    near=(M[...,6,0]>=3);unknown=(M[...,6,:2].sum(-1)==0)
    lower=M[...,:2,0].max(-1)>=3
    m=G.mat==MAT.index('water')
    groups={'all':np.ones(G.shape,bool),'water':m,'dry':~m,'direct':(G.ev==0),'vehicle':G.group==3,'under_structure':G.group==2,'estimated_dry':~m&(G.ev!=0),'exterior':~s.valid,'corrected':np.isin(G.group,[6,7])}
    for k,a in groups.items():
        roll[k]=dict(n=int(a.sum()),near_multi=int((near&a).sum()),no_positive_near_or_far=int((unknown&a).sum()),clear_conflict=int((hard&a).sum()),three_lower_returns_candidate=int((hard&lower&a).sum()))
    np.savez_compressed(base/(site+'.npz'),scan=M,terrain=G.version,delta=np.arange(7)*.5-3.)
    dump(base/(site+'.json'),dict(site=site,version=G.version,source_sha=digest,cameras=len(frames),rows=roll))
    print(site,'done',roll['all'],round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    f=acquire()
    for s in sys.argv[1:]:scan(s,f)
