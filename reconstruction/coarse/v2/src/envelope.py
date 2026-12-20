"""Signed margin inside an angular crown. Input is the original coarse profile."""
import numpy as np
def envelope(pts,base):
    m=np.full(len(pts),-99.,dtype='f4')
    for v in base.reshape(-1,148,3):
        a=v[:84].reshape(6,14,3).astype('f8')
        oy=a[:,0,1].mean()
        ox=np.median(a[:,2,0]-(a[:,2,1]-oy)/np.tan(2*np.pi/7))
        axis=np.array([ox,oy])
        rad=np.linalg.norm(a[:,:,:2]-axis,axis=2)
        xy=pts[:,:2]-axis
        ii=np.flatnonzero((np.abs(xy).max(1)<=rad.max()+.5)&(pts[:,2]>=a[0,:,2].min()-.45)&(pts[:,2]<=a[-1,:,2].max()+.45))
        if not len(ii):continue
        u=xy[ii]
        d=np.linalg.norm(u,axis=1)
        ang=np.mod(np.arctan2(u[:,1],u[:,0])*7/np.pi,14)
        k=(np.floor(ang).astype(int))%14;l=(k+1)%14
        t=ang-np.floor(ang);s=1-t
        z=a[:,k,2]*s+a[:,l,2]*t
        r=rad[:,k]*s+rad[:,l]*t
        h=pts[ii,2]
        j=np.minimum(4,np.maximum(0,np.sum(z<h,axis=0)-1))
        idx=np.arange(len(j))
        f=np.clip((h-z[j,idx])/np.maximum(.01,z[j+1,idx]-z[j,idx]),0,1)
        limit=r[j,idx]*(1-f)+r[j+1,idx]*f
        margin=np.minimum(np.minimum(h-z[0],z[-1]-h),limit-d)
        m[ii]=np.maximum(m[ii],margin)
    return m
