"""Primary diagnostic maps for open mechanical floors, over-height perimeter beams and occlusion."""
from repair4 import *
from decide4 import stage
from quick import gallery
from shapely.geometry import Polygon
import warnings
def terraces():
    return [k for k in readlist()if stage(DATA/k)['deck']]
def viewgrid(k):
    r=Roof(DATA/k);a=stage(r.q);d=a['deck'];units=a['models']
    top=d['top'];floor=d['floor']['z'];v=unit(np.array(units[0]['evidence']['facing_vector'])[:2]);u=np.array([v[1],-v[0]])
    if (r.R.T@u)[0]<0:u=-u
    mat=np.stack([u,v],1);w=base(k);plane,_,hi=plane_parts(w,top)
    points=sh.get_coordinates(plane)@mat
    lo=points.min(0)-.33;up=points.max(0)+.33;step=max(.029,(up-lo).max()/1250.)
    nx,ny=np.ceil((up-lo)/step).astype('i')
    y,x=np.mgrid[:ny,:nx];xy=(np.stack([x,y],2)*step+lo)@mat.T
    pos=r.local(xy.reshape(-1,2));Y,X=r.at(pos)
    z=r.d['depth'][Y,X].reshape(ny,nx);counts=r.d['counts'][Y,X].reshape(ny,nx)
    mask=sh.contains_xy(plane,xy[:,:,0],xy[:,:,1])&~sh.contains_xy(hi,xy[:,:,0],xy[:,:,1])
    photo=cv2.imread(str(r.q/'survey.png'))[Y,X].reshape(ny,nx,3)
    raw=photo.copy();raw[~mask]=42
    pic=cv2.applyColorMap(np.round(255*np.nan_to_num((z-floor+.24)/(top-floor+.5)).clip(0,1)).astype('u1'),cv2.COLORMAP_TURBO)
    pic[~np.isfinite(z)]=76;pic[counts<1]=55;pic[~mask]=32
    exposure=sh.contains_xy(sh.from_geojson(d['cut']),xy[:,:,0],xy[:,:,1])
    result=raw.copy();result[exposure]=.52*result[exposure]+np.array([55,205,95])*.48
    anchors=[]
    for o in units:
        xy0=np.asarray(o['evidence']['axis'][:2])@mat-lo
        anchors.append(xy0);uv=np.rint(xy0/step).astype('i')
        cv2.circle(result,tuple(uv),5,(34,23,238),2)
    dest=D/'roofstudy'/k;dest.mkdir(parents=True,exist_ok=True)
    for name,img in [('visible',raw),('height',pic),('current',result)]:cv2.imwrite(str(dest/(name+'.jpg')),img)
    P=np.array([xy[0,0],xy[0,-1],xy[-1,-1],xy[-1,0]])
    panels=[]
    for f,C in primary(r.q,False):
        tag=f['i'];eye=unit(C['C']-np.r_[P.mean(0),top])
        data=[]
        for height in (top,floor):
            uv,z0=views.project(C,np.c_[P,np.full(4,height)])
            warp=cv2.getPerspectiveTransform(uv.astype('f'),np.float32([[0,0],[nx-1,0],[nx-1,ny-1],[0,ny-1]]))
            data.append(cv2.warpPerspective(C['rgb'],warp,(nx,ny),flags=cv2.INTER_LINEAR,borderValue=(38,38,38)))
        panels.append((eye[2],str(tag)+' / '+str(round(eye[2],2)),data[0]))
    gallery([(s,p)for w,s,p in sorted(panels,reverse=True)[:6]],dest/'rectified.jpg',2,680,342)
    np.savez(dest/'grid.npz',orig=raw,lo=lo,mat=mat,step=step,top=top,floor=floor,z=z,mask=mask,count=counts,centers=np.asarray(anchors),xy=xy)
    samples=mask&(counts>0)&np.isfinite(z)
    print(k,'shape',raw.shape,round(step,3),'v',np.round(v,2),'depth coverage',round(samples.sum()/mask.sum(),2),'bands every 0.25m',np.histogram(z[samples]-floor,np.arange(-.5,3.86,.25))[0].tolist())
if __name__=='__main__':
    for k in (sys.argv[1:]or terraces()):viewgrid(k)
