"""Offline proposal adapter. No model responses are imitated or cached. Only primary view products are used."""
from pathlib import Path
from fit3 import Fit,load,save,gridcount
from rescan import peaks
import cv2,numpy as np,sys
cv2.setNumThreads(1)
def box(x,y,b,r,w,h):
    return np.rint(1000*np.array([x,y,b,r])/np.array([w,h,w,h])).clip(0,1000).astype(int).tolist()
def proposal(k,b,why,strength,**kwargs):
    return dict(kind=k,box=b,cols=kwargs.get('cols',0),rows=kwargs.get('rows',0),edge=kwargs.get('edge',''),
                evidence=why,confidence=strength,source='offline primary geometry + image',confidence_basis='rule score, not probability')
def pv(im,d):
    B,G,R=[z.astype(float)for z in cv2.split(im)]
    step=float(d['step']);h,w=B.shape
    mask=(B>R+10)&(G>R+1)&(R>25)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    out=[]
    for contour in cv2.findContours(cv2.morphologyEx(mask.astype('u1'),cv2.MORPH_CLOSE,np.ones((7,7),'u1')),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b=cv2.boundingRect(contour);sub=np.s_[y:y+b,x:x+a]
        if not (min(a,b)*step>1.05 and cv2.contourArea(contour)>.55*a*b and a*b*step*step>3 and mask[sub].mean()>.44):continue
        pos,(W,H),deg=cv2.minAreaRect(contour)
        if deg>45:W,H,deg=H,W,deg-90
        rect=cv2.getRectSubPix(cv2.warpAffine(gray,cv2.getRotationMatrix2D(pos,deg,1),gray.shape[::-1]),(max(1,int(W)),max(1,int(H))),pos)
        nx,hx=gridcount(np.median(rect,0),0,W*step)
        ny,hy=gridcount(np.median(rect,1),0,H*step)
        if 'seams' not in (hx,hy) or max(nx,ny)<3 or nx*ny<4:continue
        out.append(proposal('pv_array',box(x,y,x+a,y+b,w,h),'蓝灰面内规则明缝',73,cols=nx,rows=ny))
    return out
def heater(im,d,p):
    x,y,b,r=map(int,p['box']);transpose=(r-y)>(b-x)
    z=d['Z'];dem=d['depth'];counts=d['counts'];step=float(d['step'])
    height,width=z.shape
    if transpose:x,y,b,r=y,x,r,b;z=z.T;counts=counts.T;dem=dem.T;im=im.swapaxes(0,1)
    w=b-x;h=r-y;mid=(y+r)/2
    if not (1.0<w*step<3.15 and .2<h*step<1.3 and w/h>1.32 and .56<p['height']<2.2):return
    raw=np.s_[y:r,x:b];above=dem[raw]-z[raw]
    if np.mean((counts[raw]>=3)&(above>.5)&(above<2.35))<.26:return
    gray=im.mean(2)
    stripe=np.percentile(gray[raw],30,axis=1)
    val=float(stripe.max())
    if val<142:return
    top=y+int(np.argmax(stripe))
    sides=[]
    for sign in (-1,1):
        def section(lo,hi):
            j,k=sorted((int(mid+lo*sign*w),int(mid+hi*sign*w)))
            return np.s_[max(0,j):max(0,k),x+w//6:b-w//6]
        lower=section(.35,.74);near=section(.22,.4);far=section(.53,.77)
        if gray[lower].size<.14*w*w or np.isfinite(z[lower]).mean()<.84 or np.mean(counts[lower]>=2)<.50:continue
        rack=im[lower].astype(float);lo=np.median(rack,(0,1))
        if val-lo.mean()<32 or lo[0]<lo[2]-6 or lo.mean()>165:continue
        valid=np.isfinite(dem[near]);valid2=np.isfinite(dem[far])
        if valid.mean()<.54 or valid2.mean()<.54:continue
        gradient=np.median(dem[near][valid])-np.median(dem[far][valid2])
        if not .12<gradient<1.5:continue
        sides.append((val-lo.mean()+25*gradient,sign))
    if not sides:return
    sign=max(sides)[1]
    if len(sides)==2 and abs(sides[0][0]-sides[1][0])<9:return
    lo,hi=sorted((top-.14*w*sign,top+.84*w*sign))
    edges=('left','right') if transpose else ('top','bottom')
    bb=[lo,x,hi,b] if transpose else [x,lo,b,hi]
    return proposal('solar_thermal',box(*bb,width,height),'多视高度峰、横向亮带与相邻坡降暗面',70,edge=edges[int(sign<0)])
def unit(im,d,p):
    x,y,b,r=map(int,p['box']);step=float(d['step']);w=b-x;h=r-y
    if not (.48<min(w,h)*step<2.4 and max(w,h)*step<3.25 and max(w,h)/min(w,h)<1.75 and .58<p['height']<2.55):return
    roi=np.s_[y:r,x:b];g=d['Z'][roi];z=d['depth'][roi]
    cnt=d['counts'][roi]
    if np.mean((cnt>=3)&(z-g>.42))<.41 or np.isfinite(g).mean()<.91:return
    if np.ptp(np.nanpercentile(g,[5,95]))>.19:return
    thumb=cv2.resize(im[roi],(64,64),interpolation=cv2.INTER_CUBIC).astype(float)
    # Look for a circular dark fan inside a bright rectangular casing.
    yy,xx=np.mgrid[:64,:64];lum=thumb.mean(2);best=None
    for cy in range(21,45,5):
      for cx in range(21,45,5):
        radius=np.hypot(xx-cx,yy-cy)
        for r0 in (11,15,19,23):
            ring=lum[(radius>=r0+1)&(radius<r0+6)]
            inner=lum[radius<r0]
            if len(inner)<50 or np.median(ring)<132:continue
            contrast=float(np.median(ring)-np.median(inner))
            if contrast<36 or np.percentile(ring,22)-np.percentile(inner,78)<10:continue
            if best is None or contrast>best:best=contrast
    if best is None:return
    return proposal('hvac',box(x,y,b,r,im.shape[1],im.shape[0]),'平屋面高度峰和机箱内圆形明暗环',67)
def facade(q):
    if not(q/'walls.png').exists():return []
    H,W=cv2.imread(str(q/'walls.png'),0).shape;out=[]
    for face in load(q/'facades.json'):
        if face['y']<0:continue
        name='side%d'%face['i'];d=np.load(q/(name+'.npz'));image=cv2.imread(str(q/(name+'.png')),0);step=float(d['step'])
        ok=d['ids']>=0;z=d['depth']
        if ok.sum()<100:continue
        Y=face['y'];cut=min(112,np.percentile(image[ok],70)-28)
        mask=cv2.morphologyEx(((image<cut)&ok).astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1'))
        boxes=[]
        for x,y,w,h,num in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if not(.42<w*step<3.8 and .48<h*step<2.65 and .32<w/h<3.4 and num>.54*w*h):continue
            inside=np.s_[y:y+h,x:x+w]
            if np.mean(ok[inside])<.78 or np.ptp(np.percentile(z[inside][ok[inside]],[5,95]))>.14:continue
            s=max(2,int(.17/step));ring=np.zeros_like(ok)
            ring[max(0,y-s):y+h+s,max(0,x-s):x+w+s]=True;ring[inside]=False
            if np.sum(ring&ok)<.54*ring.sum():continue
            contrast=np.median(image[ring&ok])-np.median(image[inside])
            if contrast<31:continue
            # Retain border support on both vertical edges, avoid negative slices.
            if x<=s or x+w+s>=image.shape[1] or y<1:continue
            if min(ok[y:y+h,x-s:x].mean(),ok[y:y+h,x+w:x+w+s].mean())<.54:continue
            boxes.append([x,y,w,h,contrast,num/(w*h),len(np.unique(d['ids'][inside][ok[inside]]))])
        for x,y,w,h,contrast,fill,nview in boxes:
            repeated=any((x!=i or y!=j) and .72<a/w<1.38 and .72<b/h<1.38 and (abs(y-j)<.23*h or abs(x-i)<.22*w)for i,j,a,b,*_ in boxes)
            if not repeated and not(contrast>54 and fill>.77 and nview>=2):continue
            out.append(proposal('window',box(x,y+Y,x+w,y+Y+h,W,H),'同墙面重复暗矩形' if repeated else '多视墙面明暗边框',66,rows=1,cols=1))
    return out
def run(q):
    meta=load(q/'source.json')
    assert meta['role']=='modeling' and meta['binding']['modeling_only']
    primary={f['name']for f in meta['framebook']if f['role']=='primary'}
    review={f['name']for f in meta['framebook']if f['role']=='review'}
    assert primary==set(meta['receipts']) and not primary&review and not set(load(q/'side_sources.json'))&review
    d=dict(np.load(q/'surface.npz'));im=cv2.imread(str(q/'roof.png'));ps=peaks(d)
    obs=pv(im,d)
    for p in ps:
        item=heater(im,d,p) or unit(im,d,p)
        if item:obs.append(item)
    save(q/'peaks.json',ps);save(q/'rescan_inputs.json',{})
    # Preserve valid output from a completed model call if only part of the online run succeeded.
    used=[]
    for name,arr in [('roof',obs),('walls',facade(q))]:
        path=q/(name+'.json')
        if path.exists():
            used.append(name)
            if name=='roof':
                primary_obj=load(path)['objects']
                obs=[o for o in obs if not any(t['kind']==o['kind'] and len(t['box'])==4 and max(abs(np.array(t['box'])-o['box']))<60 for t in primary_obj)]
            continue
        if name=='walls' and not(q/'walls.png').exists():continue
        save(path,dict(objects=arr,source='offline',uncertain='local rules, inferred only'))
    # A roof scan is always present by this point. Extra local geometry hypotheses are not VLM views.
    save(q/'second.json',dict(objects=obs if 'roof' in used else [],source='offline; no additional camera'))
    save(q/'mode.json',dict(backend='hybrid' if used else 'offline',cached=used,rule='local.py',formal=False))
    Fit(q).run()
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
