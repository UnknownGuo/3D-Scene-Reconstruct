"""Choose water candidates from independent repeated multi-view labels and observed geometry.
Only weak, fragmented or missing candidates need new masks. No site/feature coordinates."""
from basis import *
from t12_evidence import render
import cv2

def bodies(s,p,a):
    v=p['v']
    seed=(v[:,:,7]>=2)|(v[:,:,6]>=2)|(a['w']>0)
    labels,n=ndi.label(ndi.binary_closing(np.pad(seed,3),disk(2))[3:-3,3:-3])
    res=[]
    for k in range(1,n+1):
        part=labels==k
        if part.sum()<120:continue
        reliable=(part&(a['w']==2)).sum()
        if reliable>.65*part.sum():continue
        zsolid=part&p['good']
        current=part&(a['w']>0)
        if current.any():h=np.median(a['level'][current])
        elif zsolid.sum()>=24:h=np.percentile(p['z'][zsolid],25)
        else:continue
        ys,xs=np.where(part)
        res.append(dict(k=k,level=float(h),area=int(part.sum()),initial=int(current.sum()),
            strong=int(reliable),rect=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]))
    return labels,res

def prepare(s):
    g,p,a=inputs(s);d,mp,cloud,dp,fs=sources(s);o,shape=properties(rect(s))
    labels,info=bodies(s,p,a);root=target(s);np.save(root/'basins.npy',labels)
    prompts=[];checkpoints={}
    for b in info:
        k=b['k'];part=labels==k;h=b['level']
        ctr=cellxy(part,o);xyz=np.c_[ctr,np.full(len(ctr),h)]
        # Prioritize oblique/nadir pairs with a broad view of the region; no manual clicks.
        candidates=[]
        for j,(n,f) in enumerate(fs.items()):
            uv,t,ok=project(xyz,f);C=f[2];w,H=f[-2:]
            cos=(C[2]-h)/np.linalg.norm(C-xyz.mean(0))
            i=np.flatnonzero(ok)
            if len(i)<140 or cos<.39:continue
            x,y=uv[i].astype(int).T
            D=depth(dp/(n+'.geometric.bin'))[y,x]
            sel=(D<=0)|(D>=t[i]-.75);i=i[sel];y=y[sel];x=x[sel]
            if len(i)<120 or len(i)<len(ctr)*.08:continue
            aux=np.load(work(s)/'aux'/(Path(n).stem+'.npz'))['p'][:,y*128//H,x*128//w]
            score=aux[5].astype(float)
            obstacle=(aux[0]>180)|(aux[6]>160)
            img0=cv2.imread(str(d/'images'/n),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
            f0=cv2.blur(img0.astype('f'),(15,15))
            rough=np.sqrt(np.maximum(0,cv2.blur(img0.astype('f')**2,(15,15))-f0**2))
            shade=f0[y,x];texture=rough[y,x]
            # Support must be present in the actual image, not only in the coarse label map.
            flat=(texture<7.5)&(shade<103)&(shade>8)&~obstacle
            if flat.sum()<70 or flat.mean()<.23:continue
            window=np.stack([x,y],axis=1)
            edge=(np.minimum.reduce([x,w-x,y,H-y])<12)
            ix=tuple(np.argwhere(part)[i].T)
            central=ndi.distance_transform_edt(part)[ix]
            merits=flat*(.3+score/255+np.clip(central/16,0,1))*(~edge)
            clicks=[]
            for order in range(3):
                l=merits.argmax()
                if merits[l]<.3:break
                pt=window[l];clicks.append(pt.tolist())
                merits*=np.minimum(1,np.linalg.norm(window-pt,axis=1)/80)**2
            if not clicks:continue
            lo,hi=np.percentile(window,[1,99],axis=0)
            lo=np.maximum([1,1],lo-(hi-lo)*.20-12)
            hi=np.minimum([w-1,H-1],hi+(hi-lo)*.20+12)
            priority=cos*.52+len(i)/len(xyz)*.45+np.mean(score[flat])/255*.4+flat.mean()*.38
            candidates.append(dict(j=j,name=n,box=np.r_[lo,hi].round().astype(int).tolist(),clicks=clicks,k=k,priority=priority,cos=cos,flat=float(flat.mean()),aux=float(np.mean(score[flat]))))
        order=sorted(candidates,key=lambda r:-r['priority'])
        prompts.extend(order[:20])
        print(s,k,b['area'],b['level'],len(order),flush=True)
    save(root/'prompts.json',dict(s=s,verified=load(work(s)/'dev_input.json')['dense'],dir=str(d/'images'),bodies=info,prompts=prompts))

if __name__=='__main__':
    for s in get_sites():prepare(s)
