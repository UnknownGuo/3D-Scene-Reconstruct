"""Geometric independent-view confidence for measured targets behind early terrain hits.
Report this alongside (never instead of) the existing sight.cpp counts. Numerical
agreement here means shared MVS support, not an independent acquisition.
"""
from core import *
from observations import Survey,depth
from rays import agree
from exchange import MAT
import sys
def measure(site,folders,dest,previous=None,compute_only=False):
    src=[x/site/'hits.npz'for x in folders]
    rows=[dict(np.load(p))for p in src]
    ids,at=np.unique(np.concatenate([a['index']for a in rows]),return_index=True)
    y=np.concatenate([a['endpoint']for a in rows])[at].astype(float)
    c=np.concatenate([a['camera']for a in rows])[at].astype(int)
    cache=None
    if previous is not None:
        cache=np.load(Path(previous)/(site+'.npz'))
        cache_meta=load(Path(previous)/(site+'.json'))
        # Reuse only exactly matching ray records from an unchanged, verified roster.
        old_roster=load(Path(cache_meta['source'][0]['path']).parent/'results.json')['observations']
        for p in src:req(load(p.parent/'results.json')['observations']==old_roster,'unmatched camera or target roster')
        missing=~np.isin(ids,cache['ray_index'])
        ids=ids[missing];y=y[missing];c=c[missing]
    frames=Survey(site).cameras()
    cen=np.array([a['C']for a in frames])
    unit=lambda a:a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-7)
    start=unit(y-cen[c])
    data=np.zeros((len(y),7),np.uint16)
    error=np.full(len(y),np.inf)
    for i,f in enumerate(frames if len(y)else []):
        h,w=f['shape']
        zz=(y-f['C'])@f['R'].T
        pix=zz@f['K'].T;z=zz[:,2]
        good=(z>1)&(i!=c)&(pix[:,0]>=z)&(pix[:,0]<(w-1)*z)&(pix[:,1]>=z)&(pix[:,1]<(h-1)*z)
        k=np.flatnonzero(good)
        if not len(k):continue
        # Cross-check measured centres do not lie on the same viewing line as the original.
        dots=np.einsum('ij,ij->i',start[k],unit(y[k]-f['C']))
        data[k,0]+=1
        k=k[abs(dots)<=np.cos(np.radians(5.))]
        if not len(k):continue
        data[k,1]+=1
        u,v=np.floor(pix[k,:2]/z[k,None]).astype(int).T
        d=depth(f);valid=agree(d,u,v)
        ind=k[valid]
        data[ind,2]+=1
        observed=d[v[valid],u[valid]]
        dev=observed-z[ind]
        margin=np.maximum(.20,.0025*observed)
        ok=np.abs(dev)<=margin
        data[ind[ok],3]+=1
        err=np.abs(dev)
        data[ind[dev>margin],4]+=1;data[ind[dev< -margin],5]+=1
        data[ind[err<.10],6]+=1
        error[ind]=np.minimum(error[ind],err)
        if i%300==0:print(site,i,len(y),int((data[:,3]>0).sum()),flush=True)
    dest.mkdir(parents=True,exist_ok=True)
    add=len(ids)
    if cache is not None:
        ix=np.concatenate([ids,cache['ray_index']]);order=np.argsort(ix)
        ids=ix[order];data=np.concatenate([data,cache['other']])[order];error=np.concatenate([error,cache['err']])[order]
    print('fresh',site,add,'total',len(ids),flush=True)
    np.savez_compressed(dest/(site+'.npz'),ray_index=ids,other=data,err=error)
    save(dest/(site+'.json'),dict(site=site,source=[dict(path=str(p),sha=sha(p))for p in src],keys=['visible','separated','stable','supports','sees_behind','occluded','within_10cm'],code=sha(__file__),count=len(ids),fresh=add,reused=sha(Path(previous)/(site+'.npz'))if previous is not None else None))
    if compute_only:return
    for folder,a in zip(folders,rows):classify(site,folder,dest,a)
def classify(site,folder,dest,a=None):
    if a is None:a=dict(np.load(folder/site/'hits.npz'))
    c=np.load(dest/(site+'.npz'));ids=c['ray_index'];look=np.searchsorted(ids,a['index'])
    req(np.array_equal(ids[look],a['index']),'not a subset of the registered measured endpoints')
    data=c['other'][look];support=data[:,3];free=data[:,4]
    b=np.load(folder/site/'support_exact.npz')
    strong=b['strong'];obs=a['source']==0;wet=a['material']==MAT.index('water')
    known=a['type']>0
    res={}
    for key,q in dict(all=~obs,observed=obs,water=wet&~obs,dry=~obs&~wet,contact=known&~obs,old_vote=~obs&strong,dry_vote=~obs&strong&~wet,water_vote=~obs&strong&wet,
            old_ledger=~obs&(strong|b['asset']),dry_repeat=~obs&~wet&a['confirmed'],dry_union=~obs&~wet&(a['confirmed']|strong),wet_repeat=~obs&wet&a['confirmed']).items():
        confident=q&(support>=1)
        res[key]=dict(n=int(q.sum()),another_view=int(confident.sum()),two_extra=int(np.sum(q&(support>=2))),no_other_depth=int(np.sum(q&(data[:,2]==0))),
            ten_cm=int(np.sum(q&(data[:,6]>0))),above2m=int(np.sum(confident&(a['z_gap']>2))),direct_assets=int(np.sum(confident&known)),
            geometrically_repeated=int((confident&a['confirmed']).sum()),strong=int(np.sum(confident&strong)),seen_past_more_often=int(np.sum(confident&(free>support))))
    save(dest/folder.name/(site+'.json'),dict(source=sha(folder/site/'hits.npz'),measured=sha(dest/(site+'.npz')),checks=res))
    print('END',site,folder.name,res['dry_vote'],'contacts',res['contact']['another_view'],flush=True)
if __name__=='__main__':
    for s in sys.argv[4:]or sites:measure(s,[Path(x)for x in sys.argv[2:4]],Path(sys.argv[1]))
