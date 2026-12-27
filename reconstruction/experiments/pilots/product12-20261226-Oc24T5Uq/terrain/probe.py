"""Score the terrain at exact measured endpoint XY and transit positions.
The original hit is reprojected too, to detect stale frames or sign errors."""
from sources import *
from sampler import Terrain
from observations import depth
from clearscan import acquire,task,free
import sys
def run(site,phase,variant,f):
    v=Terrain(site,O/variant/'out')
    root=QA/'paired'/phase;dst=O/variant/'qa'
    ledger=np.load(root/(site+'.npz'));idx=np.flatnonzero(ledger['selected'])
    if variant=='final4h':
        dst=QA/'final_support';dst.mkdir(exist_ok=True)
    rep=load(root/(site+'.json'));assert rep['mesh']==v.version
    x=ledger['hit'][idx];y=ledger['endpoint'][idx]
    assert np.all(np.isfinite(x+y))
    # Scan quarter-points of the actual segment and the surface directly above the measured depth.
    a=np.arange(5)*.25
    l=x[:,None,:]+(y-x)[:,None,:]*a[:,None]
    ray=l.copy();l[:,:,2]=v(l[:,:,:2])
    ok=np.isfinite(l[:,:,2]);l[:,:,2]=np.where(ok,l[:,:,2],ray[:,:,2])
    coords=np.concatenate([x[:,None,:],y[:,None,:],l],axis=1)
    p,o,S=task(coords.reshape(-1,3))
    files=P/'buildings/obs'/site/'cameras.json'
    assert sha(files)==load(P/'qa/observations'/(site+'.json'))['cameras_sha']
    frames=load(files);n=0
    for j,frame in enumerate(frames):
        C=np.asarray(frame['C']);R=np.array(frame['R']);K=np.array(frame['K'])
        h,w=frame['shape'];projected=(p-C)@(K@R).T
        u,vv,z=projected.T
        if not np.any((z>0)&(u>0)&(z*w>u)&(vv>0)&(z*h>vv)):continue
        d=depth(frame);n+=1
        k=np.r_[R.ravel(),C,K[0,0],K[1,1],K[0,2],K[1,2]].astype('f8')
        f(len(p),p.ctypes.data,o.ctypes.data,k.ctypes.data,w,h,d.ctypes.data,S.ctypes.data)
    results=S.reshape(-1,7,4)
    old=np.load(P/'qa'/phase/site/'support_exact.npz')
    initial=old['score'][idx]
    change=int(np.count_nonzero(free(initial)!=free(results[:,0])))
    positive=free(results[:,2:])&ok
    print(site,'cameras',n,'rows',len(idx),'original_signdiff',change,'all',positive.sum(0),'above2m',np.count_nonzero((ledger['ground_minus_endpoint'][idx]>2)&positive[:,-1]),'near_dense_lower',np.count_nonzero((ledger['flag'][idx]==6)&positive[:,-1]),flush=True)
    np.savez_compressed(dst/(site+'_probe.npz'),rows=idx,points=l,ray=ray,valid=ok,scores=results,strong_map=positive,original_vote_change=change,source_hash=sha(root/(site+'.npz')))
if __name__=='__main__':
    f=acquire()
    for site in sys.argv[3:]:run(site,sys.argv[1],sys.argv[2],f)
