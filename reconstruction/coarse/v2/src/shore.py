"""Recheck existing ground beside mapped water using only bound construction images."""
from clockwork import *
from common import Grid
from scipy import ndimage as ndi
from sight import depth
import time
def small(gi):
    r=receipt(gi)
    x=np.frombuffer((loc('photos')/r['image']).read_bytes(),'u1')
    assert hashlib.sha256(x).hexdigest()==r['source_sha256']
    im=cv2.imdecode(x,cv2.IMREAD_REDUCED_COLOR_8|cv2.IMREAD_IGNORE_ORIENTATION)
    data=path(gi).with_suffix('.npz')
    assert sha(data)==r['npz_sha256']
    lm=np.load(data)['label_map']
    d=np.load(V/'cache/dense'/f'{gi}.npz')
    assert str(d['src'])==r['source_sha256'] and str(d['weights'])=='6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9'
    return im,lm,d['water']
def collect():
    g=Grid(ev['grid']);b=dict(np.load(before/'ground.npz'));w=b['cat']==6
    lab,n=ndi.label(w,np.ones((3,3)))
    sel=np.bincount(lab.ravel())[lab]>=30
    dist,nn=ndi.distance_transform_edt(~(sel&w),return_indices=True)
    owner=lab[tuple(nn)]
    zref=np.r_[np.nan,ndi.median(b['grade'],lab,np.arange(1,n+1))]
    # Follow contiguous low-return areas past the initial search radius. A box
    # cutoff otherwise creates an artificial straight shore across a body.
    low=np.load(wk/'support.npz')['low']
    mask=b['domain']&(abs(b['grade']-zref[owner])<2.25)
    smooth=ndi.uniform_filter((low<3).astype('f'),size=5)
    active=ndi.binary_propagation((sel&w)&mask,mask=mask&(smooth>.49))
    ix=mask&((dist*g.s<=42)|ndi.maximum_filter(active,size=13))
    print('contiguous extra',np.sum(ix&(dist*g.s>42)))
    rr,cc=np.where(ix)
    p=np.c_[g.xy(rr,cc),b['grade'][ix]]
    src=loc('dense')
    rows={r['filename']:r for r in csv.DictReader((src/'inventory.csv').read_text().splitlines())}
    ids=get(V/'area/dense_done.json');Ks=get(wk/'depth_poses.json')
    rec={k:np.zeros(len(p),'f') for k in ('n','s','h','strong','d','dark','sky','smooth','b','g','r','grad','bright','shadow','nd','house')}
    t0=time.time()
    for j,gi in enumerate(ids):
        c=cams[str(gi)]
        uv,z=proj(p,c)
        ok=(uv[:,0]>30)&(uv[:,0]<c['w']-30)&(uv[:,1]>30)&(uv[:,1]<c['h']-30)&(z>0)
        ok&=(c['C'][2]-p[:,2])>.47*np.linalg.norm(p-c['C'],axis=1)
        subset=np.flatnonzero(ok)
        if not len(subset):continue
        rs=rows[Path(c['file']).name]
        dep=depth(rs['filename'],rs)
        h,w=dep.shape
        fx,fy,cx,cy=Ks[str(gi)]
        a=(p[subset]-c['C'])@np.array(c['R']).T
        u,v=np.floor(a[:,:2]/a[:,2:]*[fx,fy]+[cx,cy]).astype(int).T
        m=(u>=1)&(v>=1)&(u<w-1)&(v<h-1)
        sub=subset[m];u=u[m];v=v[m]
        dz=dep[v,u]
        kept=(dz<=0)|(dz>z[sub]-1.2)
        sub=sub[kept]
        uvn=uv[sub]/[c['w'],c['h']]
        im,lm,d=small(gi)
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f')
        grad=np.sqrt(cv2.blur(gray**2,(7,7))-cv2.blur(gray,(7,7))**2+1e-2)
        def at(x):
            col,row=(uvn*np.array(x.shape[:2][::-1])).astype(int).T
            return x[row,col]
        B,G,R=at(im).astype('f').T;lm=at(lm);pr=at(d).astype('f')/255;L=at(gray);gr=at(grad)
        zq=dict(n=1,s=(lm==6),h=(lm==2),strong=pr>.50,d=pr,dark=L<78,sky=(B>R+8)&(B>G-1),smooth=gr<6.5,
              b=B,g=G,r=R,grad=gr,bright=L,shadow=(L<95)&(G>R+1)&(gr<7),nd=dz[kept]<=0,house=np.isin(lm,[1,3,7]))
        for k,x in zq.items():rec[k][sub]+=x
        if j%20==0:print(j,len(p),len(sub),round(time.time()-t0,2))
    np.savez(wk/'shore.npz',rc=np.c_[rr,cc],distance=dist[ix]*g.s,ref=zref[owner[ix]],owner=owner[ix],**rec)
    print('sampled',len(ids),len(p),'views',np.percentile(rec['n'],[5,50,95]))
if __name__=='__main__':collect()
