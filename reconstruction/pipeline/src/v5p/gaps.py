"""Find testable gaps without looking at any held-out data."""
from basis import *
from t12_evidence import render
import cv2
def prepare(s):
    d,mp,c,dp,fs=sources(s)
    out=target(s)
    g,p,a=inputs(s)
    o,shape=properties(rect(s))
    y,x=np.indices(shape)
    # Include fixed raw controls and provisional heights in addition to unmodelled gaps.
    ref=((a['src']==1)|(a['src']==3))&((y*11+x*19)%7==0)
    w=np.load(out/'water.npz')['w']
    mask=((a['src']==0)|ref)&(w==0)
    r=np.load(baseline(s)/'render.npz')
    solid=np.isin(r['layer'],[0,9])&(r['rgb'][:,0]>r['rgb'][:,1]*1.15)&(r['rgb'][:,0]>150)
    tri=r['xyz'][solid]+np.r_[o,0]

    flags=np.zeros((mask.sum(),len(fs)),'u1')
    rgb=np.zeros((mask.sum(),len(fs),3),'u1')
    xyz=np.c_[cellxy(mask,o),p['grade'][mask]]
    cfg=CFG['stereo']
    K=8
    quality=np.zeros((len(xyz),len(fs)),'f')
    mats=[];centres=[]
    gray=np.empty((len(fs),*next(iter(fs.values()))[-2:][::-1]),'u1')
    for j,(n,f) in enumerate(fs.items()):
        R,t,C,intr,w,h=f
        im=cv2.imread(str(d/'images'/n),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
        assert im.shape==(h,w)
        gray[j]=im
        mats.append(intr@np.column_stack([R,t]))
        centres.append(C)
        uv,z,ok=project(xyz,f)
        cos=(C[2]-xyz[:,2])/np.maximum(1.,np.linalg.norm(C-xyz,axis=1))
        ii=np.flatnonzero(ok&(cos>.39)&(uv[:,0]>=18)&(uv[:,0]<w-18)&(uv[:,1]>=18)&(uv[:,1]<h-18))
        if not len(ii):continue
        u,v=np.int32(uv[ii]).T
        D=depth(dp/(n+'.geometric.bin'))[v,u]
        usable=(D==0)|(z[ii]-D<1.35)
        if len(tri):
            q=render(tri,np.zeros((len(tri),3),'u1'),f)[1]
            usable&=q[v,u]>=z[ii]-.3
        det=masks((h,w),dets(s,n,'new'))[v,u]
        flags[ii,j]=det
        rgb[ii,j]=np.asarray(Image.open(d/'images'/n))[v,u]
        usable&=(det&65)==0
        quality[ii,j]=usable*(cos[ii]+.16*((D>0)&(abs(D-z[ii])<1.35)))
    eligible=(quality>0).sum(1)>=2
    xyz=xyz[eligible];quality=quality[eligible];flags=flags[eligible];rgb=rgb[eligible]
    centres=np.array(centres)
    chosen=[];supported=[]
    # Prefer angular diversity, do not count duplicate frames.
    diversity=np.zeros_like(quality)
    for i in range(K):
        ids=(quality+diversity*(quality>0)).argmax(1)
        score=quality[np.arange(len(ids)),ids]
        chosen.append(ids);supported.append(score>0)
        quality[np.arange(len(ids)),ids]=0
        separation=np.linalg.norm(centres[ids,None,:]-centres[None,:,:],axis=-1)
        diversity=.20*np.minimum(1,separation/28.) if not i else np.minimum(diversity,.20*separation/28.)
    indices=np.stack(chosen,axis=1)
    active=np.stack(supported,axis=1)
    loc=np.argwhere(mask)[eligible]
    np.savez_compressed(out/'gap_sources.npz',flags=flags,rgb=rgb,loc=loc,xyz=xyz,active=active,indices=indices,mats=mats,centres=centres,names=list(fs),base_type=a['src'][tuple(loc.T)])
    assert np.array_equal(np.load(out/'grey.npy'),gray)
    print(s,len(xyz),np.bincount(a['src'][tuple(loc.T)],minlength=5),np.bincount(active.sum(1)),flush=True)
if __name__=='__main__':
    for s in get_sites():prepare(s)
