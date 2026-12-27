"""Find vertical host surfaces in the registered shell. Do not invent an occluded facade."""
from survey import *
from scipy.ndimage import gaussian_filter1d
def normalize(v):return v/max(1e-9,np.linalg.norm(v))
up=np.array([0.,0.,1.])
def choose(cam,q,n):
    samples=q[::max(1,len(q)//120)]
    best=[]
    for name,C in cam.cams.items():
        if views.get_role(name)!='primary':continue
        a=normalize(C['C']-q.mean(0));cos=a@n
        if cos<.15:continue
        uv,d=views.project(C,samples);h,w=C['shape']
        good=(d>1)&(uv[:,0]>2)&(uv[:,1]>2)&(uv[:,0]<w-3)&(uv[:,1]<h-3)
        if good.mean()<.10:continue
        best.append((good.mean()*cos**1.3*min(75,C['K'][0,0]/max(1.,np.median(d))),name))
    return sorted(best,reverse=True)
def photo(cam,n,q,dep=True):
    ncam=cam.cams[n];uv,d=views.project(ncam,q);h,w=ncam['shape']
    x,y=np.rint(uv).astype(int).T;a=(d>1)&(x>=0)&(x<w)&(y>=0)&(y<h)
    x=x.clip(0,w-1);y=y.clip(0,h-1)
    if dep:
        z=cam.depth(n)[y,x];a&=(z>0)&(np.abs(z-d)<.68)
    return cam.image(n)[y,x],a
def bands(dst,cam,data,get):
    # Material 20 is the upstream glazed strip class, not a site or object ID.
    t=data['v'][data['f']];m=data['mat'];s=data['seg']
    N=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);area=np.linalg.norm(N,axis=1);N/=np.maximum(area,1e-10)[:,None]
    bands=[];sheets=[]
    vertical=(m==20)&(s>=0)&(abs(N[:,2])<.1)
    for k in np.unique(s[vertical]):
        sel=(s==k)&vertical
        n=N[np.where(sel,area,-1).argmax()];sel&=(N@n>.997)
        v=t[sel].reshape(-1,3);U=normalize(np.cross(up,n));a=v@U;bottom=v[:,2].min();top=v[:,2].max()
        if np.ptp(a)<.8 or top-bottom<.25:continue
        u=normalize(U);bmin,bmax=a.min(),a.max()
        l=v[a<bmin+.05];r=v[a>bmax-.05]
        x=u*bmin+n*np.median(v@n)+up*l[:,2].min()
        y=u*bmax+n*np.median(v@n)+up*r[:,2].min()
        H=.5*(np.ptp(l[:,2])+np.ptp(r[:,2]));W=bmax-bmin
        if H<.25:continue
        xs=np.linspace(0,1,240);ys=np.linspace(.95,.05,36)
        q=(x+(y-x)*xs[None,:,None]+up*H*ys[:,None,None]).reshape(-1,3)
        votes=[];names=[];ims=[]
        for score,name in choose(cam,q,n)[:6]:
            im,good=get(name,q,False)
            if good.mean()<.93:continue
            im=im.reshape(36,240,3);light=np.median(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)[7:30],0)
            p=gaussian_filter1d(light,1.2)-gaussian_filter1d(light,11)
            ns=np.arange(max(2,int(W/2.1)),min(20,int(W/.55))+1)
            if len(ns)<1:continue
            # Estimate period over the clear aperture. A line train has strong spectral harmonics.
            spec=np.abs(np.fft.rfft(p*np.hanning(len(p)),n=2400))/60
            def energy(k):
                j=int(round(k*10/.925))
                return np.max(spec[j-4:j+5])
            scores=[energy(k)+.39*energy(2*k)+.15*energy(3*k) for k in ns]
            names.append(cam.index[name]);votes.append(np.array(scores));ims.append(im)
            if len(votes)>=4:break
        if votes:
            consensus=np.median(votes,axis=0);cnt=int(ns[np.argmax(consensus)]);contrast=float(max(consensus))
            sheets.append(ims[0]);votes=[int(ns[v.argmax()]) for v in votes]
        else:cnt=max(2,round(W/1.35));contrast=0
        bands.append(dict(segment=int(k),p=x,q=y,height=H,normal=n,cols=cnt,contrast=contrast,votes=votes,views=names))
    for b in bands:
        W=np.linalg.norm(b['q']-b['p'])
        strong=[r['cols']for r in bands if r['contrast']>6 and abs(np.linalg.norm(r['q']-r['p'])-W)<W*.1]
        b['count_source']='local_period'
        if len(strong)>=4 and (b['contrast']<8 or b['votes'].count(b['cols'])<2 or (len(strong)>6 and b['cols']==2*np.median(strong) and strong.count(int(np.median(strong)))>=.72*len(strong))):
            b['cols']=int(round(np.median(strong)));b['count_source']='peer_inference'
    save(dst/'bands.json',bands)
    if sheets:cv2.imwrite(str(dst/'bands.png'),np.vstack(sheets))
def run(dst):
    meta=load(dst/'source.json');c,cam=setup(meta['site'],meta['bid'])
    data=dict(np.load(dst/'surface.npz'));v=data['v'];f=data['f'];R=data['R']
    from functools import lru_cache
    raw=cam.image;cam.image=lru_cache(maxsize=6)(raw)
    get=lambda name,q,d:photo(cam,name,q,d)
    bands(dst,cam,data,get)
    arr=[];sheet=[];off=0
    for i,normal in enumerate([R[:,0],R[:,1],-R[:,0],-R[:,1]]):
        n=np.r_[normal,0.];u=np.cross(up,n)
        L=(v@u).min();T=v[:,2].max()
        step=max(.035,np.ptp(v@u)/1024)
        w,h=np.ceil([np.ptp(v@u)/step,np.ptp(v[:,2])/step]).astype(int)+1
        D,ids=surface(np.c_[(v@u-L)/step,(T-v[:,2])/step,1000-v@n],f,w,h)
        p=v[f];N=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-10)
        a=(ids>=0)&(np.abs(N[ids]@n)>.63)&(abs(N[ids,2])<.32)
        Y,X=np.where(a);depth=1000-D
        q=(X[:,None]*step+L)*u+(T-Y[:,None]*step)*up+depth[a,None]*n
        im=np.full((h,w,3),48,'u1');origins=np.full((h,w),-1,'i')
        if len(q)>100:
            for _,name in choose(cam,q,n)[:5]:
                colors,b=get(name,q,True);hit=b&(origins[a]<0);im[Y[hit],X[hit]]=colors[hit]
                origins[Y[hit],X[hit]]=cam.index[name]
        ratio=float((origins>=0).sum()/max(1,len(q)))
        np.savez_compressed(dst/('side%d.npz'%i),depth=depth,ids=origins,normal=n,u=u,step=step,L=L,T=T)
        cv2.imwrite(str(dst/('side%d.png'%i)),im)
        rec=dict(i=i,x=0,y=off,w=w,h=h,visible=ratio,view_ids=np.unique(origins[origins>=0]))
        if ratio>.055:
            sheet.append(im);off+=h+12
        else:rec['y']=-1
        arr.append(rec)
    save(dst/'facades.json',arr)
    if sheet:
        atlas=np.full((off-12,max(x.shape[1] for x in sheet),3),48,'u1')
        for r in arr:
            if r['y']>=0:atlas[r['y']:r['y']+r['h'],:r['w']]=sheet.pop(0)
        cv2.imwrite(str(dst/'walls.png'),atlas)
    save(dst/'side_sources.json',cam.receipts)
    print(dst.name,'bands',len(load(dst/'bands.json')),'facades',[round(k['visible'],3)for k in arr],flush=True)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
