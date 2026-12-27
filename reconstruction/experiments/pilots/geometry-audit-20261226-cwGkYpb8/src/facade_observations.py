"""Interrogate only permitted modeling images. Return measured planes and *positive*
pass-through evidence. Invalid depth and shadows contribute no space votes."""
from topology_base import *
import registered,views,perimeter
from rhythm import local,back
from PIL import Image
import cv2
from scipy.spatial import cKDTree
def views_of(c,cam,xyz,outward,allow_review=False):
    order=[]
    for raw,v in cam.cams.items():
        role=views.get_role(raw)
        if role!='primary' and not allow_review:continue
        p,z=views.project(v,xyz)
        h,w=v['shape']
        good=(z>1)&(p[:,0]>=3)&(p[:,0]<w-4)&(p[:,1]>=3)&(p[:,1]<h-4)
        if good.mean()<.65:continue
        d=v['C']-xyz.mean(0);d=d/np.linalg.norm(d);cos=d[:2]@outward
        if cos<.12:continue
        lo=np.maximum(0,np.floor(p[good].min(0)-24)).astype(int);hi=np.minimum([w,h],np.ceil(p[good].max(0)+24)).astype(int)
        score=float(good.mean()*cos**.72*(v['K'][0,0]/np.median(z[good]))**.54)
        order.append(dict(index=cam.index[raw],role=role,raw=raw,_reader=cam.read,crop=[*lo,*hi],normal_cos=float(cos),score=score,d=d))
    order.sort(key=lambda q:-q['score'])
    # Prefer physically separated views. A duplicate image cannot confirm an edge.
    selected=[]
    while order and len(selected)<6:
        def merit(q):
            sep=min([np.linalg.norm(q['d']-p['d']) for p in selected],default=2.)
            return q['score']*min(1.,sep/.17)
        m=max(range(len(order)),key=lambda i:merit(order[i]))
        if merit(order[m])<.75:break
        selected.append(order.pop(m))
    return selected
def grid(X,c,st=.2):
    x,y,X0,Y0=sh.from_geojson(c['roof']).bounds
    return X[(X[:,0]>x-st)&(X[:,0]<X0+st)&(X[:,1]>y-st)&(X[:,1]<Y0+st)]
def wall_grid(a,b,z0,z1,step=.18):
    t=b-a;w=np.linalg.norm(t);t=t/w;n=np.array([t[1],-t[0]])
    u,h=np.meshgrid(np.arange(.1,w,step),np.arange(z0,z1,step))
    return np.c_[a+t*u.reshape(-1,1),h.ravel()],n,u.shape
def records_of(cam,rows):
    return [{k:v for k,v in a.items()if k not in ('_reader','raw','d')}for a in rows]
def stored_photo(cam,row,path):
    """Use the signed color source, same crop and no added graphics."""
    a,b,c,d=row['crop'];rgb=cam.image(row['raw'])[b:d,a:c,::-1]
    Image.fromarray(rgb).save(path,quality=96,subsampling=0)
def probe(dest):
    import scene
    k='B060';c=load('inventory.json')[k];cam=registered.Cameras()
    T=load('objects/B060/fit.json')['T'];x0,x1=0.,9.45
    a,b=back(T,np.array([[x0,0.],[x1,0.]]))
    xyz,n,shape=wall_grid(a,b,c['base']-.5,c['base']+6.1,.15)
    rows=views_of(c,cam,xyz,n)
    dest.mkdir(exist_ok=True,parents=True)
    print('views',[(r['index'],r['role'],round(r['normal_cos'],3),np.round(r['score'],1))for r in rows])
    for row in rows:
        stored_photo(cam,row,dest/('raw-%d.jpg'%row['index']))
        a0=cam.cams[row['raw']]
        print('view',row['index'],row['crop'],a0['shape'])
    cam.need_rgb=False
    masks={}
    for d in [-.5,0,.4,.8,1.2,1.6,2.,2.4]:
        x=xyz.copy();x[:,:2]-=d*n
        a=perimeter.counts(x,rows,.23)
        masks[str(d)]=a
        print('inward',d,[(h,np.count_nonzero(e>=1),np.count_nonzero(e>=2))for h,e in a.items()])
    X=grid(scene.fused_cloud(c['site'])[0],c,2.);uv=local(T,X)
    z=X[:,2]-c['base'];mask=(uv[:,0]>.0)&(uv[:,0]<9.)&(uv[:,1]>-1.5)&(uv[:,1]<3.5)&(z>-.5)&(z<6.5)
    print('points',mask.sum())
    for low in np.arange(0,5,.5):
        idx=(z>=low)&(z<low+.5)&mask
        print(low,np.histogram(uv[idx,1],np.arange(-1.,3.2,.2))[0])
    np.savez_compressed(dest/'geometry.npz',uv=uv[mask],z=z[mask],xyz=xyz,n=n,shape=shape)
    save(dest/'probes.json',dict(cameras=records_of(cam,rows),depth=masks,hashes=cam.receipts))
if __name__=='__main__':probe(P2/'analysis/porch_probe')
