"""Post-lock evidence stratification. Retain weak hits in the denominator."""
from sources import *
from sampler import Terrain
from observations import depth
from clearscan import acquire,task,free
import sys
folder=QA/'final_support'
def rows(site):
    ledger=QA/'paired/clear4h'/(site+'.npz')
    a=np.load(ledger)
    t=Terrain(site,O/'final4h/out')
    assert t.version==load(ledger.with_suffix('.json'))['mesh']
    u=(a['source']!=0)&(a['material']!=MAT.index('water'));dy=a['ground_minus_endpoint']
    physical=u&(a['flag']>=4)&(a['peer']>0)&(abs(a['dense_layer']-a['endpoint'][:,2])<=.35)
    idx=np.flatnonzero(physical&(dy>.25))
    p=a['endpoint'][idx];top=p.copy();top[:,2]=t(p[:,:2])
    assert np.all(np.isfinite(top)) and np.array_equal(top[:,2]-p[:,2],dy[idx])
    return ledger,a,t,idx,p,top
def reproject(site,f):
    ledger,a,t,idx,p,top=rows(site)
    x,o,v=task(np.stack([p,top,p+[0,0,2.]],axis=1).reshape(-1,3))
    src=load(P/'qa/observations'/(site+'.json'));assert src['modeling_only']
    roster=P/'buildings/obs'/site/'cameras.json';assert sha(roster)==src['cameras_sha']
    frames=load(roster);assert all(c['role']=='modeling'for c in frames)
    n=0
    for frame in frames:
        C=np.asarray(frame['C']);R=np.array(frame['R']);K=np.array(frame['K'])
        h,w=frame['shape'];u,vv,z=((x-C)@(K@R).T).T
        # Same valid pinhole footprint as the original scorer.
        if not np.any((z>0)&(u>0)&(z*w>u)&(vv>0)&(z*h>vv)):continue
        dep=depth(frame);n+=1
        k=np.r_[R.ravel(),C,K[0,0],K[1,1],K[0,2],K[1,2]].astype('f8')
        f(len(x),x.ctypes.data,o.ctypes.data,k.ctypes.data,w,h,dep.ctypes.data,v.ctypes.data)
    scores=v.reshape(-1,3,4)
    ref=np.load(P/'qa/clear4h'/site/'support_exact.npz')['target'][idx]
    assert np.array_equal(scores[:,0],ref)
    np.savez_compressed(folder/(site+'_rx.npz'),rows=idx,ray_id=a['ray_id'][idx],ledger=sha(ledger),scores=scores,cameras=n,registered=len(frames))
    print(site,len(idx),'cameras',n,'total',len(frames),'endpoint agreement',len(ref),flush=True)
def summary(site):
    ledger,a,t,idx,p,top=rows(site)
    v=np.load(folder/(site+'_rx.npz'));assert str(v['ledger'])==sha(ledger)and np.array_equal(v['rows'],idx)
    x=v['scores'];strong=free(x)
    assert np.array_equal(x[:,0],np.load(P/'qa/clear4h'/site/'support_exact.npz')['target'][idx])
    above=strong[:,1];rx=strong[:,2];surface=(x[:,0,0]>=3)
    assigned=a['selected'][idx];high=top[:,2]-p[:,2]>2
    bed=(p[:,:2]-t.origin)/t.step;rc=np.floor(bed).astype('i');cell=rc[:,0]+rc[:,1]*t.shape[1]
    z=np.load(folder/(site+'_probe.npz'));both,pos1,pos2=np.intersect1d(z['rows'],idx,return_indices=True)
    assert np.array_equal(z['strong_map'][pos1,-1],above[pos2])
    report={}
    for scope,active in [('all',np.ones(len(idx),bool)),('high',high),('high_first_strong',high&assigned)]:
        report[scope]={}
        for k,mask in [('eligible',active),('eligible_end_3',active&surface),('top_free',active&above),('end3_top_free',active&surface&above),
                ('rx_free',active&rx),('end3_rx_free',active&surface&rx),('joint',active&surface&above&rx),('end3_initial',active&surface&assigned)]:
            report[scope][k]=dict(rows=int(mask.sum()),cells=int(len(np.unique(cell[mask]))))
    report['end3_rx_free_high_ids']=a['ray_id'][idx[high&surface&rx]].tolist()
    return report
if __name__=='__main__':
    if sys.argv[1]=='summary':
        rows_by={s:summary(s)for s in os.environ['SITES'].split()}
        total={q:{k:{j:sum(o[q][k][j]for o in rows_by.values())for j in ['rows','cells']}for k in next(iter(rows_by.values()))[q]}for q in ['all','high','high_first_strong']}
        dump(QA/'receiver.json',dict(sites=rows_by,pooled=total))
        print(total)
    else:
        f=acquire()
        for s in sys.argv[1:]:reproject(s,f)
