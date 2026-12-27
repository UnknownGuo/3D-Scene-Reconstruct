"""Offline turntable contact sheets. Every frame rasterizes the actual geometry;
only display pixels are copied to the reading computer, never a machine-readable mesh."""
from draw4 import *
FRAME_COUNT=16
def sheet(sc,camera_direction,dst,w=666,h=444,aa=1.33):
    v,f,labels,col=sc
    w1,h1=round(w*aa),round(h*aa)
    theta0=math.atan2(camera_direction[1],camera_direction[0])
    height=np.clip(camera_direction[2]/max(np.linalg.norm(camera_direction[:2]),1e-4),.42,1.21)
    angles=theta0+np.arange(FRAME_COUNT)*np.pi/8.
    views=[unit(np.array([np.cos(t),np.sin(t),height]))for t in angles]
    pts=v[np.unique(f)]
    center=.5*(np.max(pts,axis=0)+np.min(pts,axis=0))
    axes=[basis(d)for d in views]
    scale=min(np.min(np.array([w1/2,h1/2])/np.maximum(.03,np.max(abs((pts-center)@R[:,:2]),axis=0)))for R in axes)/1.06
    sun=unit(np.array([-.63,-.27,.91]))
    a=v[f];N=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    N=N/np.maximum(1.e-10,np.linalg.norm(N,axis=1)[:,None])
    bg=bgr('eef1ef')
    atlas=np.empty((h*4,w*4,3),'u1');atlas[:]=bg
    signal=[]
    for i,(d,R)in enumerate(zip(views,axes)):
        cam=R,center@R,scale,np.array([(w1-1)*.5,(h1-1)*.5])
        depth,idx=cast(v,f,cam,w1,h1);valid=idx>=0;region=np.where(valid,depth,1.e4).astype('f')
        gain=.59+.14*N[:,2]+.17*np.abs(N@d)+.27*(N@sun).clip(0,1)
        mat=col*gain.astype('f')[:,None];shade=np.ones_like(region)
        for r,power in ((2,.115),(7,.07)):
            near=cv2.erode(region,np.ones((2*r+1,2*r+1),'u1'))
            shade-=np.clip((region-near)*scale/r-1.6,0,1)*power
        signal.append(int(valid.sum()))
        need(signal[-1]>valid.size*.001,'empty turntable')
        rgb=np.full(idx.shape+(3,),0,'u1');rgb[:]=bg
        rgb[valid]=np.clip(mat[idx[valid]]*shade[valid,None],0,255).astype('u1')
        tile=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
        x=i%4*w;y=i//4*h;atlas[y:y+h,x:x+w]=tile
    need(cv2.imwrite(str(dst),atlas,[cv2.IMWRITE_WEBP_QUALITY,89]),'turntable')
    return dict(file=dst.name,sha=digest(dst),frames=len(views),azimuth_step_deg=22.5,min_foreground=min(signal),frame=[w,h])
def one(k,stamp,g,obs,dest):
    dest.mkdir(parents=True,exist_ok=True);state=dest/'orbit.json'
    if state.exists():
        data=load(state)
        if data['sha']==stamp and all(digest(dest/r['file'])==r['sha']for r in data['sets']):return
    points,look,focus,slant,ids=frames(g,obs);view=scene(g,obs)
    sheets=[sheet(view,look,dest/'orbit.webp')]
    if ids:
        sheets.append(sheet(isolated(obs,ids),slant,dest/'partorbit.webp'))
    write(state,dict(key=k,sha=stamp,sets=sheets,ids=ids))
    print(now(),k,'orbit',len(sheets),flush=True)
def runall(label,selected):
    failed=[]
    if label.startswith('pilot_'):keys=selected
    else:
        loc,seal=read_release(label)
        keys=[k for k in seal['keys']if not selected or k in selected or k.split('/')[0]in selected]
    for k in keys:
        try:
            if label.startswith('pilot_'):
                p=D/'runs'/label[6:]/k/'plan.json';h,g,obs=read_scene(k,load(p));stamp=digest(p);dest=D/'docs'/label/k
            else:
                a,g,obs=read_assembly(loc,seal,k);stamp=seal['keys'][k]['assembly'];dest=asset(k)
            one(k,stamp,g,obs,dest)
        except Exception as exc:
            print('FAILED',k,exc,traceback.format_exc());failed.append(k)
    need(not failed,failed);print('ORBIT COMPLETE',len(keys))
if __name__=='__main__':runall(sys.argv[1],sys.argv[2:])
