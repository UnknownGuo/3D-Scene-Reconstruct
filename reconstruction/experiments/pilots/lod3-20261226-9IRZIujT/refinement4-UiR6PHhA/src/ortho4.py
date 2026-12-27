"""Parallax-aware, masked survey from two distinct modelling directions."""
from registry4 import *
from scipy.ndimage import distance_transform_edt
from math import ceil
from quick import gallery
cv2.setNumThreads(1)
def valid_xy(h,w,uv,b=0):
    return (uv[:,0]>=b)&(uv[:,1]>=b)&(uv[:,0]<w-1-b)&(uv[:,1]<h-1-b)
def denoise(a,good):
    p=cv2.GaussianBlur(np.where(good,a,0).astype('f'),(5,5),1.1)
    w=cv2.GaussianBlur(good.astype('f'),(5,5),1.1)
    return np.where(w>.22,p/np.maximum(w,.01),0)
def mosaic(q):
    data=dict(np.load(q/'surface.npz'));Z=data['Z'];h,w=Z.shape;step=float(data['step'])
    depth=data['depth'];dz=depth-Z
    strong=(data['counts']>=2)&np.isfinite(dz)&(dz>-.65)&(dz<4.)
    relief=denoise(dz,strong)
    elevated=Z+np.clip(relief,-.26,3.6)
    yy,xx=np.where(np.isfinite(Z))
    xy=(np.c_[xx,yy]*step+data['lo'])@data['R'].T
    xyz=np.c_[xy,elevated[yy,xx]]
    vectors=[];ranking=[];rgbs=[];indexes=[]
    for row,C in primary(q):
        i=row['i'];indexes.append(i)
        uv,z=views.project(C,xyz);H,W=C['shape']
        ok=(z>.1)&valid_xy(H,W,uv)
        x,y=uv.round().astype(int).T
        x=x.clip(0,W-1);y=y.clip(0,H-1)
        err=C['z'][y,x]-z
        base=C['K'][0,0]/np.maximum(z,1)
        front=np.where(C['z'][y,x]>0,np.exp(-np.abs(err)*1.25),.55)
        direction=np.array(row['dir'])
        score=base*np.clip(direction[2],.05,1)**1.5*(.12+.88*front)
        border=np.minimum.reduce([x,y,W-x-1,H-y-1])
        score*=np.minimum(.5+border/42.,1.)
        ranking.append(np.where(ok,score,0).astype('f'))
        rgbs.append(C['rgb'][y,x]);vectors.append(direction)
    scores=np.stack(ranking);colors=np.stack(rgbs)
    v=np.stack(vectors);ii=np.arange(len(xx))
    choose=scores.argmax(0)
    gap=np.linalg.norm(v[:,None]-v[None,:],axis=2)
    other=scores*(np.clip((gap[:,choose]-.105)*2,0.,1.))
    second=other.argmax(0)
    valid=[scores.max(0)>0,other.max(0)>0]
    ids=[]
    for tag,sel,ok in zip(('survey','parallax'),[choose,second],valid):
        img=np.full((h,w,3),48,'u1')
        img[yy[ok],xx[ok]]=colors[sel[ok],ii[ok]]
        m=np.full((h,w),-1,'i');m[yy[ok],xx[ok]]=np.array(indexes)[sel[ok]];ids.append(m)
        need(cv2.imwrite(str(q/(tag+'.png')),img),'write')
    np.savez_compressed(q/'ortho.npz',sources=np.stack(ids),relief=relief)
    rec=dict(primary=digest(q/'primary.json'),frames=indexes,shape=[h,w],step=step,second_fraction=float(valid[1].mean()),
             products={n:digest(q/n)for n in ['survey.png','parallax.png','ortho.npz']})
    commit(q/'ortho.json',rec)
def process(k):
    q=DATA/k
    if (q/'ortho.json').exists():return
    mosaic(q)
    print(now(),k,'OK')
if __name__=='__main__':
    ks=sys.argv[1:]
    if not ks:ks=sorted(readlist())
    for k in ks:
        if '/' in k:process(k)
        else:
            for name in readlist():
                if name.startswith(k+'/'):process(name)
