"""Assess ground appearance from registered, non-occluded views. No inference from grey defaults."""
from basis import *
from t12_evidence import render
from time import time
def rays(s):
    out=target(s);d,mp,c,dp,fs=sources(s);o,shape=properties(rect(s))
    g,p,a=inputs(s)
    # Heights in the original development sample are immutable in this experiment.
    mask=a['src']>0;xyz=np.c_[cellxy(mask,o),a['h'][mask]]
    before=np.load(baseline(s)/'render.npz')
    take=(before['rgb'][:,0]>150)&(before['rgb'][:,0]>before['rgb'][:,1]*1.25)&np.isin(before['layer'],[0,9])
    tri=before['xyz'][take]+np.r_[o,0]
    tab=np.zeros((len(xyz),14),'u2');refs=np.zeros((len(xyz),3,2),'u2')
    rgb=np.zeros((len(xyz),3),'f');wt=np.zeros(len(xyz),'f')
    for j,(n,f) in enumerate(fs.items()):
        uv,t,ok=project(xyz,f);ii=np.flatnonzero(ok)
        if not len(ii):continue
        x,y=uv[ii].astype(int).T
        slope=(f[2][2]-xyz[ii,2])/np.linalg.norm(f[2]-xyz[ii],axis=1)
        depth0=depth(dp/(n+'.geometric.bin'))
        d0=depth0[y,x];dh=(d0-t[ii])*slope
        valid=(slope>=.4)&((d0==0)|(abs(dh)<=.53))
        if len(tri):
            Ds=render(tri,np.zeros((len(tri),3),'u1'),f)[1]
            valid&=Ds[y,x]>=t[ii]-.22
        i=ii[valid];x=x[valid];y=y[valid];slope=slope[valid]
        if not len(i):continue
        close=(d0[valid]>0)&(abs(dh[valid])<=.32)
        seg=masks(depth0.shape,dets(s,n,'new'),False)[y,x]
        ap=np.load(work(s)/'aux'/(Path(n).stem+'.npz'))['p']
        aux=ap[:,y*ap.shape[1]//depth0.shape[0],x*ap.shape[2]//depth0.shape[1]].T
        image=np.asarray(Image.open(d/'images'/n))[y,x].astype(float)
        R,G,B=image.T;bright=(G+R+B)/3
        hard=(seg&2)>0;plant=(seg&8)>0;soil=(seg&16)>0
        wet=((seg&32)>0)|(aux[:,5]>=140)
        foreground=((seg&69)>0)&~(hard|plant|soil)
        obstacle=wet|foreground
        clear=~obstacle
        gray=(np.ptp(image,axis=1)<np.maximum(12.,.188*bright))&(bright>20)&(bright<237)
        vegetation=(G>R*.994)&(G>B*1.10)&(G-B>5)&(G>14)
        brown=(R>B*1.2)&(R>G*1.065)&(R-G>6)
        # No more than one local class per pixel. Keep conflicting evidence separately.
        h=clear&~plant&~soil&(hard|(aux[:,1]>140))
        v=clear&~hard&~soil&(plant|(aux[:,3]>140))
        b=clear&~hard&~plant&(soil|(aux[:,4]>140))
        assert not ((h&v)|(h&b)|(v&b)).any()
        for k,hit in enumerate([h,v,b]):
            for rank in [0,1]:
                sel=i[hit&(tab[i,k]==rank)];refs[sel,k,rank]=j+1
        tab[i]+=np.stack([h,v,b,close&h,close&v,close&b,clear,clear&close,gray&clear,vegetation&clear,brown&clear,wet,foreground,np.ones(len(i),bool)],1)
        strength=clear*slope*(.4+.6*close)
        rgb[i]+=strength[:,None]*image;wt[i]+=strength
    colors=np.zeros((*shape,3),'u1');colors[mask]=clip8(rgb/np.maximum(.01,wt[:,None]))
    evidence=np.zeros((*shape,tab.shape[1]),'u2');evidence[mask]=tab
    np.savez_compressed(out/'material_views.npz',evidence=evidence,mask=mask,refs=refs,names=list(fs),rgb=colors)
    print(s,len(fs),len(xyz),int((tab[:,0]>=2).sum()),int((tab[:,3]>=2).sum()),flush=True)
if __name__=='__main__':
    for s in get_sites():rays(s)
