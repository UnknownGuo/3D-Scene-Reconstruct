"""Replay the original model-only multi-view columns. Preserve all columns and out of range rows."""
from sources import *
from sampler import Terrain
def compare(paths):
    a=np.load(A/'checks/fit.npz');b=np.load(A/'checks/air.npz')
    o=np.array(load(A/'work/A/pack.json')['geometry']);xy=a['xy']-o[:2]
    r,c=a['r'],a['c'];states=b['state'].reshape(-1,9,4).astype('i')
    surf,air,mask,strong=states.transpose((2,0,1))
    angle=np.take(np.array([int(i).bit_count() for i in range(256)]),mask)
    hard=(air>=np.maximum(3,surf*2.5+1))&(angle>=2)&(strong>=1)
    cap=a['prior']+np.where(hard.any(1),.5*(hard.argmax(1)-4)-.30,np.inf)
    assert np.allclose(cap,a['cap'],atol=1e-5)
    assert np.array_equal(b['index'][r,c],np.arange(len(xy)))
    assert np.allclose(b['point'][:,:2],a['xy'],rtol=0,atol=.0001)
    data={};m=np.arange(len(xy))
    rows=dict(xy=xy,r=r,c=c,cap=cap-o[2])
    def check(label,z):
        j=np.rint((z-b['point'][:,2])*2).astype('i')
        ok=(j>=0)&(j<9)
        diag=ok&hard[m,j.clip(0,8)]
        flag=z>cap
        rows[label+'_free']=diag;rows[label+'_above']=flag;rows[label+'_z']=z-o[2];rows[label+'_bin']=j
        data[label]=dict(N=len(m),clear_bins=int(hard.any(1).sum()),outside=int((~ok).sum()),same_bin_hit=int(diag.sum()),above_ceiling=int(flag.sum()),above_and_inside=int((flag&ok).sum()),max_excess_m=float((z-cap).max(initial=0)))
        return diag
    assert np.array_equal(check('old_closure',a['z']),a['air'])
    for name,path in paths.items():
        T=Terrain('a_full',path)
        assert np.array_equal(np.floor((xy-T.origin)*2).astype(int),np.c_[c,r])
        check(name,T(xy)+o[2])
    print(data,flush=True)
    return rows,data
if __name__=='__main__':
    import sys
    target=O/sys.argv[1]
    rows,data=compare({'v1':O/'versions/v1/out','v2':O/'candidate/out','v3':target/'out'})
    np.savez_compressed(target/'qa/air_rows.npz',**rows)
    dump(target/'qa/air.json',data)
