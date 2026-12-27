"""Only model-role, hash checked inputs. Make local metric maps; no labels, evaluation masks or manual coordinates."""
from foundation import *
import cv2,ctypes as ct,re,views,registered,catalog,pixelcheck
from scipy.spatial import ConvexHull
cv2.setNumThreads(1)
def require_manifest(site,j,seal,scene):
    need(j['id']==site and j['lock_sha256']==scene['lock'],'wrong site')
    need(scene['binding']['modeling_only'] is True and len(j['frames'])==scene['binding']['frames'],'model set')
    need(all(f['role']=='modeling' and Path(f['name']).name==f['name'] for f in j['frames']),'non-modeling frame refused')
    need(digest('job.json')==seal[scene['coarse']+'/job.json'],'changed job')
    need(digest(src(j['geometry']))==j['files'][j['geometry']],'geometry')
    need(catalog.verify_registration(None,j)==scene['binding'],'registration mismatch')
def setup(site,bid):
    need(re.fullmatch(r'[a-zA-Z0-9_]+',site) and re.fullmatch(r'B[0-9]+',bid),'scene or building name')
    folder=ROOT/'batch'/site
    os.chdir(folder)
    j=load('job.json')
    require_manifest(site,j,load('binding.json'),load('scene.json'))
    c=load('inventory.json')[bid]
    need(c['target']==bid and c['site']==site and c['category']=='building','nonbuilding')
    camera=registered.Cameras()
    return c,camera
def surface(pts,f,w,h):
    pt=np.ascontiguousarray(pts,'d');fs=np.ascontiguousarray(f,'i')
    out=np.full((h,w),np.inf,'f');ids=np.full((h,w),-1,'i')
    pixelcheck.raster(w,h,len(fs),*[ct.c_void_p(q.ctypes.data) for q in (pt,fs,out,ids)])
    return out,ids
def ortho(c,cam,model,dst):
    v,f,m,t=model
    poly=sh.from_geojson(c['roof']);u=axes(poly)[:,0];R=np.array([u,[u[1],-u[0]]]).T
    lo=(v[:,:2]@R).min(0)-.32;hi=(v[:,:2]@R).max(0)+.32
    step=max(.026,(hi-lo).max()/1320)
    w,h=np.ceil((hi-lo)/step).astype(int)
    xy=(v[:,:2]@R-lo)/step
    z0=v[:,2].max()+1000
    zz,ids=surface(np.c_[xy,z0-v[:,2]],f,w,h)
    ok=ids>=0;hh=z0-zz;hh[~ok]=np.nan
    iy,ix=np.where(ok)
    xyz=np.c_[(np.c_[ix,iy]*step+lo)@R.T,hh[ok]]
    # full registered frames selected using only footprint, pose and scale
    rows=views.auto_pick(c,cam.cams,cam.index)
    framebook=[];stack=[];cloud=[];receipt={}
    score=np.zeros(len(xyz));rgb=np.full((len(xyz),3),48,np.uint8);chosen=np.full(len(xyz),-1,np.int32)
    centre=v.mean(0);centre[2]=np.nanmedian(hh)
    for role,items in rows.items():
      for row in items:
        n=row['name'];cc=cam.cams[n];i=cam.index[n]
        delta=cc['C']-centre;ang=delta/np.linalg.norm(delta)
        framebook.append(dict(i=i,name=n,role=role,dir=ang,crop=row['crop']))
        if role!='primary': continue
        im=cam.image(n);depth=cam.depth(n)
        uv,dist=views.project(cc,xyz)
        x,y=np.rint(uv).astype(int).T;H,W=depth.shape
        a=(dist>.05)&(x>=0)&(x<W)&(y>=0)&(y<H)
        x=x.clip(0,W-1);y=y.clip(0,H-1)
        diff=dist-depth[y,x];good=depth[y,x]>0
        sc=ang[2]**3*(cc['K'][0,0]/np.maximum(dist,1))*(.55+.45*np.clip(np.minimum.reduce([x,W-1-x,y,H-1-y])/65,0,1))
        sc*=np.where(~good,.65,np.where(abs(diff)>3,.15,np.where(abs(diff)>1.6,.7,1)))
        better=a&(sc>score);rgb[better]=im[y[better],x[better]]
        score[better]=sc[better];chosen[better]=i
        # Backproject MVS samples onto the same XY lattice, avoiding relief-displaced height estimates.
        ax,ay,bx,by=row['crop']
        sub=depth[ay:by,ax:bx];yy,xx=np.where(np.isfinite(sub)&(sub>0))
        q=(np.c_[xx+ax+.5,yy+ay+.5,np.ones(len(xx))]@np.linalg.inv(cc['K']).T*sub[yy,xx,None])@cc['R']+cc['C']
        X,Y=np.rint((q[:,:2]@R-lo)/step).astype(int).T
        j=(X>=0)&(Y>=0)&(X<w)&(Y<h)&(q[:,2]>c['base']-.8)&(q[:,2]<z0-990)
        q=q[j];X=X[j];Y=Y[j]
        grid=np.full((h,w),-np.inf,'f');np.maximum.at(grid,(Y,X),q[:,2])
        grid=cv2.dilate(grid,np.ones((3,3),np.uint8));grid[~np.isfinite(grid)]=np.nan
        stack.append(grid)
        front=(q[:,2]>hh[Y,X]+.09)|(q[:,2]<c['z0']-1)
        cloud.append(np.c_[q[front][::4],np.full(len(q[front][::4]),i)].astype('f'))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',category=RuntimeWarning)
        z=np.nanmedian(np.stack(stack),axis=0)
    count=np.isfinite(stack).sum(0);dz=z-hh
    photo=np.full((h,w,3),48,np.uint8);photo[ok]=rgb
    cv2.imwrite(str(dst/'roof.png'),photo)
    norm=np.uint8(np.nan_to_num(dz,nan=0).clip(-.6,1.8)*92+64)
    colored=cv2.applyColorMap(norm,cv2.COLORMAP_TURBO);colored[(~ok)|(count<2)]=42
    cv2.imwrite(str(dst/'relief.png'),colored)
    selected=np.full((h,w),-1,np.int32);selected[ok]=chosen
    np.savez_compressed(dst/'surface.npz',R=R,lo=lo,step=step,Z=hh,depth=z,counts=count,chosen=selected,v=v,f=f,mat=m,seg=t)
    np.savez_compressed(dst/'cloud.npz',xyz=np.vstack(cloud))
    return framebook
def main(site,bid,dst):
    c,cam=setup(site,bid);db=load('readback.json');v,f,m,t=pixelcheck.model('.',c)
    dst=Path(dst);dst.mkdir(exist_ok=True,parents=True)
    frames=ortho(c,cam,(v,f,m,t),dst)
    save(dst/'source.json',dict(site=site,bid=bid,base=c['base'],roof=c['z0'],framebook=frames,role='modeling',
        receipts=cam.receipts,job=digest('job.json'),blend=digest('model.blend'),mesh=digest('readback.npz'),binding=load('scene.json')['binding']))
    print(site,bid,'primary',len(cam.receipts),'geometry',len(f),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
