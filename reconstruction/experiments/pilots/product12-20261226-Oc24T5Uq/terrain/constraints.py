"""Check level compatibility independently of inherited surface provenance."""
from sources import *
from sampler import Terrain
from clearscan import free
def returned(site,a,dependencies):
    # A label attached to an old mesh is not by itself a height measurement.
    if a.ray_cap is None:
        j=load(bind(dependencies,S/site/'job.json'))
        u=j['base']['grid.npz'];g=np.load(bind(dependencies,R/u,j['files'][u]))
        h=g['mid'];valid=(g['num']>0)&np.isfinite(h)
    else:
        q=load(bind(dependencies,A/'work/A/pack.json'));src=np.load(bind(dependencies,A/'work/A/base.npz'))
        h=src['top']-np.float32(q['geometry'][2]);valid=np.isfinite(h)
    return np.where(valid,h,np.nan).astype('f')
def assess(site,a,t,md,prev,scans):
    z=(t.z[...,0]+t.z[...,2])*.5
    dense=returned(site,a,md);d=free(scans[...,6,:]);wet=t.mat==MAT.index('water')
    tnear=scans[...,6,0];tair=scans[...,6,1]
    low=scans[...,:6,0];count=low.max(-1);peak=low.argmax(-1)
    level=z+np.float32(.5)*peak.astype('f')-3.
    below=(dense<z-.40)&(abs(dense-level)<.61)&(count>=3)
    # The two independent checks are the depth vote and placement of a lower
    # dense layer. They have shared imagery. Do not call them independent data.
    restart=below&d&(count>tnear)&~wet
    reproj=np.isfinite(prev)
    estimates=np.where((reproj|restart)&below,dense,prev)
    near_peak=nd.convolve(np.isfinite(estimates).astype('u1'),np.ones((3,3),'u1'),mode='constant')
    stable=(near_peak>=2)&np.isfinite(estimates)
    # An observed flag with no upper surface but a lower voted raw layer can be wrong.
    mismatch=(t.ev==0)&restart&stable
    measured=(t.ev==0)|((tnear>=3)&(tair<tnear))
    keep=(measured&~d)|((t.ev==0)&~mismatch)
    floor=np.where(stable,estimates-.35,z-.30)
    floor=np.where(keep,z,floor)
    # Shore projection and vegetation can produce internally consistent depth beyond a physical bank.
    # Use the nearest connected water surface as a conservative lower limit in the near-shore strip.
    bank=np.full(t.shape,-np.inf,'f')
    if wet.any():
        distance,nn=nd.distance_transform_edt(~wet,return_indices=True)
        bank=np.where((distance*.5<=5.)&~wet,z[tuple(nn)]+.015,-np.inf)
    floor=np.minimum(z,np.maximum(floor,bank)).astype('f')
    estimates=np.where(stable,estimates,np.inf)
    return dict(floor=floor,keep=keep,shore=bank,original_direct=(t.ev==0),mismatch=mismatch,stable=stable,
        aim=estimates,near=tnear,far=tair,level=dense,free=d)
