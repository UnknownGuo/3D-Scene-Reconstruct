"""Re-rectify potentially mountable service bays on a single rigid vertical plane.
The surface patch under the frame is evaluated separately on the actual mesh.
All input pixels and depths are from the primary cameras recorded by the facade pass.
"""
from registry4 import *
from bay_study4 import initial,profile
from ownership4 import read_release,read_assembly,write
from rays4 import length,unit
from physical4 import Z
import numpy as np
import warnings
import cv2
cv2.setNumThreads(1)
def guess(face,o,t):
    info=profile(face,t);r=t['rect'];l,top,b,bot=map(int,r);kind=o['kind']
    need(info is not None and info['visible']>=.39 and info['coverage']>.68,'insufficient visible front')
    need(o['confidence']>=68 and kind in ('garage','shutter','window','door'),'weak semantic cue')
    need(t['desc']['quality']!='pattern_completion'and t['desc']['contrast']>=12,'unresolved local silhouette')
    width,H=info['width'],info['height']
    if kind in ('garage','shutter'):need(1.89<width<8.5 and 1.48<H<5.4,'door scale')
    else:need(.51<width<6.62 and .5<H<3.64,'frame scale')
    z=face.wall[top:bot,l:b]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);z=np.nanmedian(z,axis=0)
    dx=(np.arange(len(z))+.5-.5*len(z))*face.step
    usable=np.isfinite(z);need(np.sum(usable)>9,'little support')
    slopes=np.linspace(-.58,.58,233);d=z[usable][None,:]-slopes[:,None]*dx[usable]
    q2,q8,q92,q98=np.percentile(d,[2,8,92,98],axis=1)
    j=np.argmin(q92-q8+.38*(q98-q2)+.065*np.abs(slopes))
    b0=slopes[j]
    need(q92[j]-q8[j]<min(.77,.35+.07*width),'strong depth break')
    U=unit(face.u+face.n*b0);N=unit(np.cross(U,Z));M=np.stack([U,Z,N]).T
    need(np.linalg.det(M)>.999 and N@face.n>.83,'orientation')
    xmid=face.L+(l+b)*face.step*.5
    origin=face.u*xmid+Z*(face.T-.5*(top+bot)*face.step)+face.n*(q92[j]+.025)
    W=width/(face.u@U)
    return dict(W=W,H=H,origin=origin,axes=M,spread=q92[j]-q8[j],support=info['coverage'],visible=info['visible'],
                kind=kind,confidence=o['confidence'],side=face.side,original=t['original'],proposal=o,rect=r,tag=t['id'])
def chart(a):
    W,H=float(a['W']),float(a['H']);M=np.asarray(a['axes']);O=np.asarray(a['origin'])
    # The fractional chart has one pixel per 0.625 percent of the proposal width and height.
    y,x=np.mgrid[-120:121,-120:121]/160.
    return O+W*x[:,:,None]*M[:,0]-H*y[:,:,None]*M[:,1]
def camera_candidates(cam,q,geom,approved):
    grid=chart(geom)[40:201:10,40:201:10].reshape(-1,3)
    normal=np.array(geom['axes'])[:,2]
    candidates=[]
    for name in approved:
        need(views.get_role(name)=='primary'and name in cam.index,'not a primary facade camera')
        i=cam.index[name]
        need(cam.j['frames'][i]['role']=='modeling'and cam.j['frames'][i]['name']==name,'not a modeling image')
        C=cam.cams[name];v=unit(C['C']-np.array(geom['origin']));dot=v@normal
        if dot<.16:continue
        uv,z=views.project(C,grid);h,w=C['shape']
        valid=(z>1)&(uv[:,0]>2)&(uv[:,1]>2)&(uv[:,0]<w-3)&(uv[:,1]<h-3)
        if valid.mean()<.60:continue
        resolution=C['K'][0,0]/np.maximum(1,np.median(z))
        area=valid.mean()*dot*resolution
        candidates.append((float(area),name))
    return [n for rating,n in sorted(candidates,reverse=True)[:6]]
def sample(cam,n,grid,approved):
    C=cam.cams[n];uv,r=views.project(C,grid.reshape(-1,3));h,w=C['shape']
    x,y=uv.T;valid=(x>2)&(x<w-3)&(y>2)&(y<h-3)&(r>1)
    uv=uv.astype('f').reshape(*grid.shape[:2],2)
    photo=cam.image(n);depth=cam.depth(n)
    need(cam.receipts[n]==approved[n],'source pixel/depth receipt')
    rgb=cv2.remap(photo,uv,None,cv2.INTER_LINEAR)
    z=cv2.remap(depth,uv,None,cv2.INTER_NEAREST)
    valid=valid.reshape(z.shape);f=(z>0)&np.isfinite(z)&valid
    dz=np.full(z.shape,np.nan,'f');dz[f]=z[f]-r.reshape(z.shape)[f]
    rgb[~valid]=0
    return rgb,valid,dz
def prepare(label):
    src,seal=read_release(label)
    dest=D/'bays'/label;dest.mkdir(exist_ok=True,parents=True)
    file=digest(Path(__file__));index={};counts=Counter();reasons=Counter()
    for scene in sorted({k.split('/')[0]for k in seal['keys']}):
        cam=None
        for k,entry in seal['keys'].items():
            if not k.startswith(scene+'/'):continue
            dst=dest/k;receipt=dst/'coverage.json';q=DATA/k
            if receipt.exists():
                rec=load(receipt);need(rec['parent']==entry['assembly']and rec['code']==file,'stale grid')
            else:
                need(digest(src/k/'assembly.json')==entry['assembly'],'delivery drift')
                m=load(src/k/'assembly.json')
                choices={};reject=[]
                for face,o,t in initial(k,m):
                    try:a=guess(face,o,t)
                    except ValueError as exc:
                        reject.append(dict(uid=t['id'],reason=str(exc)));continue
                    choices[t['id']]=a
                if choices:
                    if cam is None:cam=host(scene)
                    need(digest(q/'side_sources.json')==m['inputs']['side_sources.json'],'camera receipts')
                    valid=load(q/'side_sources.json')
                    plans=defaultdict(list);results=defaultdict(list)
                    for uid,a in choices.items():
                        for n in camera_candidates(cam,q,a,valid):plans[n].append(uid)
                    for n,jobs in plans.items():
                        for uid in jobs:
                            a=choices[uid];ob=sample(cam,n,chart(a),valid)
                            results[uid].append((dict(i=cam.index[n],name=n,source=valid[n],eye=cam.cams[n]['C']),ob))
                    dst.mkdir(exist_ok=True,parents=True)
                    for uid in list(choices):
                        obs=results.get(uid,[])
                        if len(obs)<2:
                            reject.append(dict(uid=uid,reason='few matching cameras'));del choices[uid];continue
                        views0,arr=zip(*obs);rgb,ok,dz=map(np.stack,zip(*arr))
                        tmp=dst/(uid+'.partial');p=dst/(uid+'.npz')
                        with tmp.open('wb')as f:np.savez_compressed(f,rgb=rgb,valid=ok,dz=dz)
                        tmp.replace(p);choices[uid].update(views=views0,sha=digest(p),file=p.name)
                rec=dict(parent=entry['assembly'],key=k,prior=m['group_count'],choices=choices,rejected=reject,code=file)
                write(receipt,rec)
            index[k]=digest(receipt)
            counts.update(total=len(rec['choices'])+len(rec['rejected']),rejected=len(rec['rejected']),candidates=len(rec['choices']),
                         buildings=int(bool(rec['choices'])))
            reasons.update(v['reason']for v in rec['rejected'])
            if rec['choices']:print(now(),k,len(rec['choices']),flush=True)
        registered.Cameras.image.cache_clear();registered.Cameras.depth.cache_clear()
    write(dest/'index.json',dict(source=digest(src/'locked.json'),rows=index,counts=counts,tally=reasons,code=file))
    print('FACADE GRIDS',counts,reasons)
if __name__=='__main__':prepare(sys.argv[1])
