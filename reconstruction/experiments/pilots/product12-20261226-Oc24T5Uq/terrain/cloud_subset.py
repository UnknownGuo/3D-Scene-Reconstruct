"""Extract registered modeling points only where two-metre ambiguity persists."""
from sources import *
from observations import Survey,clouds,batches
from clearscan import free
def extract(s):
    q=np.load(QA/'final_support'/(s+'_rx.npz')); z=np.load(QA/'paired/clear4h'/(s+'.npz'));idx=q['rows'];sc=q['scores']
    sel=(z['ground_minus_endpoint'][idx]>2)&free(sc)[:,2]&(sc[:,0,0]>=3)
    if not sel.any():return
    xy=z['endpoint'][idx[sel],:2];lo=xy.min(0)-5;hi=xy.max(0)+5
    p,h,tf=clouds(s);roster=load(P/'qa/observations'/(s+'.json'))
    assert roster['modeling_only']and roster['cloud_sha256']==h and sha(p)==h
    xx=[];nn=[];ids=[]
    for i,X,N in batches(p,tf,Survey(s).shift,500000):
        k=np.flatnonzero(((X[:,:2]>=lo)&(X[:,:2]<=hi)).all(axis=1))
        if not len(k):continue
        ids.append(i+k);xx.append(X[k])
        if N is not None:nn.append(N[k])
    points=np.concatenate(xx)
    normal=np.concatenate(nn) if nn else np.full_like(points,np.nan)
    np.savez_compressed(QA/'final_support'/(s+'_rx_cloud.npz'),xyz=points,normals=normal,index=np.concatenate(ids),sha=h,limits=np.r_[lo,hi])
    print(s,len(points),lo,hi,flush=True)
if __name__=='__main__':
    for s in os.environ['SITES'].split():extract(s)
