from sampler import Terrain
from sources import *
def check(site,where=OUT):
    t=Terrain(site,root=where)
    records=load(P/'objects/wheel_priors.json')[site]
    if not records:return {}
    pts=np.asarray([v['xyz']for v in records.values()]);zz=t(pts[:,:,:2]);d=zz-pts[:,:,2]
    span=np.ptp(d,axis=1);warp=.5*abs(d[:,0]-d[:,1]-d[:,2]+d[:,3]);mean=d.mean(1)
    print(site,len(records),'span20',sum(span>.20),'warp08',sum(warp>.08),'warp12',sum(warp>.12),'mean40',sum(abs(mean)>.4),'max',np.round([span.max(),warp.max(),max(abs(mean))],3))
    return {k:dict(d=q,warp=b,span=c,mean=a)for k,q,b,c,a in zip(records,d,warp,span,mean)}
if __name__=='__main__':
    for path in [OUT,O/'candidate/out']:
        data={}
        for s in os.environ['SITES'].split():
            if (path/s/'ready.json').exists():data[s]=check(s,path)
        dump(path.parent/'qa/wheels.json',data)
