"""Triangulate elongated bright cylinders by their own image observations.
Plane coordinates x,y use the metric axes of the existing survey. z remains world height."""
import math
from registry4 import *
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
cv2.setNumThreads(1)
def length(x):
    return np.sqrt(np.sum(x*x,axis=-1))
def unit(x):
    return x/max(1e-9,length(x))
def canonical(u):
    return -u if u[np.abs(u).argmax()]<0 else u
def left(u):
    return np.array([-u[1],u[0]])
def corners(c,u,w,h):
    return np.array([c+i*u*w*.5+j*left(u)*h*.5 for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]])
def dbox(p,rect):
    d=np.maximum(np.array(rect[:2])-p,p-np.array(rect[2:]))
    return length(np.maximum(d,0))
class Roof:
    def __init__(self,q):
        self.q=q;self.key=str(q.relative_to(DATA))
        d=self.d=dict(np.load(q/'surface.npz'))
        self.Z=d['Z'];self.s=float(d['step']);self.R=d['R'];self.lo=d['lo']
        self.h,self.w=self.Z.shape;self.ext=np.array([self.w,self.h])*self.s
        self.mask=np.isfinite(self.Z);self.zz=np.nanmedian(self.Z)
        self.high=np.nanpercentile(self.Z,99.9);self.low=np.nanpercentile(self.Z,.1)
        self.out,self.idx=distance_transform_edt(~self.mask,return_indices=True)
        self.dz=d['depth']-self.Z
    def world(self,xy):
        return (np.array(xy)+self.lo)@self.R.T
    def local(self,world):
        return np.asarray(world)[...,:2]@self.R-self.lo
    def pixels(self,xy):
        return np.rint(np.asarray(xy)/self.s).astype(int)
    def at(self,xy):
        x,y=self.pixels(xy).T
        return y.clip(0,self.h-1),x.clip(0,self.w-1)
    def roof(self,xy):
        y,x=self.at(xy)
        return self.Z[tuple(self.idx[:,y,x])]
    def distance(self,xy):
        p=np.asarray(xy)
        return self.out[self.at(p)]*self.s+length(np.maximum(np.maximum(-p,p-self.ext),0))
    def denorm(self,b):
        return np.asarray(b)*np.tile(self.ext,2)/1000
    def xyz(self,xy,z):
        return np.r_[self.world(xy),z]
def project_line(C,r,pixels):
    d=(np.c_[np.array(pixels)+.5,np.ones(len(pixels))]@np.linalg.inv(C['K']).T)@C['R']
    return (d[:,:2]@r.R)/np.minimum(-.01,d[:,2:])
def patches(r,C,fid,below=.56):
    im=C['rgb'];h,w=im.shape[:2];Cz=C['C'][2]
    if Cz-r.high<2.:return []
    phi=r.local(C['C']);ref=r.zz+.72
    z=(np.r_[r.world(.5*r.ext),ref]-C['C'])@C['R'][2]
    scale=C['K'][0,0]/max(3,z)
    if scale<6:return []
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    hi=(np.min(im,axis=2).astype('f')*.62+gray*.38)
    k=int(np.clip(round(scale*.075),2,5))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    blur=cv2.blur(gray,(int(scale*1.35)//2*2+1,)*2)
    # Enumerate observations before matching instead of taking a connected MVS plateau as one machine.
    rects=[]
    for th in (228,175,126,248):
        fg=((hi>th)&(gray.astype(float)-.55*blur>th*.27)).astype('u1')
        fg=cv2.morphologyEx(fg,cv2.MORPH_OPEN,kernel)
        for c in cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,b,t=cv2.boundingRect(c)
            if min(x,y,w-x-b,h-y-t)<2 or not .5*scale<max(b,t)<4.8*scale:continue
            if cv2.contourArea(c)<max(6,.046*scale**2):continue
            pos,(a,s),deg=cv2.minAreaRect(c)
            if s>a:deg+=90;a,s=s,a
            if not (1.68<a/max(s,1)<11 and .085*scale<s<1.05*scale):continue
            fill=cv2.contourArea(c)/(a*s)
            if fill<.53:continue
            i,j=map(round,pos)
            contrast=int(gray[j,i])-float(blur[j,i])
            if contrast<11:continue
            u=np.radians(deg);d=np.array([np.cos(u),np.sin(u)])
            rects.append((np.array(pos),d,a,s,fill,contrast,int(gray[j,i])))
    if not rects:return []
    uv=np.array([[p,p-d*a*.5,p+d*a*.5,p+left(d)*s*.5]for p,d,a,s,*t in rects])
    L=project_line(C,r,uv.reshape(-1,2)).reshape(-1,4,2)
    P=phi+L*(ref-Cz);pos=P[:,0];slopes=L[:,0]
    good=r.distance(pos)<(np.minimum(2.6+max(below-.56,0),(max(abs(r.high-ref),abs(r.low-ref))+1.85+max(below-.56,0))*length(slopes))+.5)
    axes=P[:,2]-P[:,1];spans=length(axes)
    good&=(spans>.72)&(spans<3.6)&(length(slopes)<1.9)
    found=[]
    for i in np.flatnonzero(good):
        center,d,a,s,fill,contrast,val=rects[i]
        span=spans[i];u=canonical(axes[i]/span)
        transverse=2*abs((P[i,3]-P[i,0])@left(u))
        if transverse<.10 or transverse>1.26:continue
        merit=(fill*.67+np.clip((contrast-10)/110,0,1)*.34+np.clip((val-115)/140,0,1)*.23-
               .17*abs(math.log(span/1.9))-.15*abs(math.log(transverse/.43)))
        j,k=center.round().astype(int)
        md=float(C['z'][k,j])
        d0=np.r_[center+.5,1]@np.linalg.inv(C['K']).T@C['R']
        found.append(dict(fid=fid,p=pos[i],slope=slopes[i],u=u,w=span,b=transverse,camZ=Cz,ref=ref,
                          uv=center,axis=d,pixels=a,level=val,score=merit,z0=(Cz+d0[2]*md) if np.isfinite(md) and md>0 else None))
    result=[]
    for item in sorted(found,key=lambda m:-m['score']):
        if any(length(o['p']-item['p'])<.23 and abs(o['u']@item['u'])>.86 for o in result):continue
        result.append(item)
        if len(result)>=85:break
    return result
def triangulate(r,obs,below=.56):
    if len(obs)<2:return []
    pos,slopes,u,width,bri,fids,rank,cz=[np.array([o[k]for o in obs])for k in ('p','slope','u','w','level','fid','score','camZ')]
    ref=obs[0]['ref']
    # Intersect calibrated centre rays, then use all inliers in a robust bundle.
    size=min(max(r.high-r.low+2.,3.5),7.)
    a,b=np.triu_indices(len(pos),1)
    f=(fids[a]!=fids[b])&(np.abs(np.sum(u[a]*u[b],1))>.933)&(np.abs(np.log(width[a]/width[b]))<.42)
    a,b=a[f],b[f]
    ds=slopes[a]-slopes[b];dp=pos[a]-pos[b]
    base=length(ds);hgt=-np.sum(ds*dp,1)/np.maximum(base**2,.0001)
    err=length(dp+hgt[:,None]*ds)
    f=(base>.17)&(err<.18)&(hgt>=r.low-ref-below-.19)&(hgt<r.high-ref+3.8)
    a,b,hgt=a[f],b[f],hgt[f];xyz=.5*(pos[a]+pos[b]+(slopes[a]+slopes[b])*hgt[:,None])
    above=ref+hgt-r.roof(xyz)
    f=(r.distance(xyz)<.32)&(above>-below+.03)&(above<3.35)
    a,b,hgt,xyz=a[f],b[f],hgt[f],xyz[f]
    order=np.argsort(-(rank[a]+rank[b]))
    groups=[];used=set()
    for k in order:
        i,j=a[k],b[k]
        if (int(i),int(j)) in used:continue
        p=xyz[k];z=hgt[k];span=(width[i]+width[j])/2
        size_ok=(np.abs(u@u[i])>.896)&(np.abs(np.log(width/span))<.48)
        for _ in range(3):
            delta=length(pos+z*slopes-p)
            ids=np.flatnonzero(size_ok & (delta<np.clip(.119*span,.16,.285)))
            if len(ids)<2:break
            ids=ids[np.argsort(delta[ids]-.045*rank[ids])]
            ids=ids[np.unique(fids[ids],return_index=True)[1]]
            ss=slopes[ids];pp=pos[ids]
            xx=ss-ss.mean(0)
            den=(xx*xx).sum()
            if den<.013:break
            z=-np.sum(xx*(pp-pp.mean(0)))/den
            p=(pp+ss*z).mean(0)
        if len(ids)<2 or den<.013:continue
        errors=length(pp+z*ss-p);rms=np.sqrt((errors**2).mean())
        if rms>.177:continue
        for a0 in ids:
            for b0 in ids:
                if a0<b0:used.add((a0,b0))
        up=z+ref-r.roof(p)
        if not -below<up<3.25 or r.distance(p)>.31:continue
        span=np.median(width[ids]*(cz[ids]-z-ref)/(cz[ids]-ref))
        if not .78<span<3.28:continue
        dn=canonical(unit(np.median(np.sign(u[ids]@u[i])[:,None]*u[ids],0)))
        dep=[obs[ii]['z0'] for ii in ids if obs[ii]['z0'] is not None]
        stereo=np.median(dep) if dep else None
        score=float(np.mean(rank[ids])+.23*min(6,len(ids))+.23*min(1.,np.sqrt(den))-.9*rms)
        geom=dict(xy=p,z=z+ref,u=dn,w=span,n=len(ids),above=up,contrast=np.median(bri[ids]),
                  depth=stereo,grade=score,rms=rms,baseline=np.sqrt(den),
                  support=[dict(frame=fids[ii],uv=obs[ii]['uv'],span_px=obs[ii]['pixels'],axis=obs[ii]['axis']) for ii in ids])
        groups.append(geom)
    chosen=[]
    for g in sorted(groups,key=lambda o:-o['grade']):
        if any(length(g['xy']-o['xy'])<.48*min(g['w'],o['w'])+.16 for o in chosen):continue
        chosen.append(g)
    return chosen
def process(k,force=False,below=.56):
    cache="rays.json" if below==.56 else "wide_rays.json"
    q=DATA/k
    if not force and (q/cache).is_file():return
    r=Roof(q);obs=[]
    for f,C in primary(q,check=False):obs+=patches(r,C,f['i'],below)
    result=triangulate(r,obs,below)
    commit(q/cache,dict(below=below,tracks=result,source=digest(q/'primary.json'),observations=len(obs)))
    print(now(),k,len(obs),'observations',len(result),'tracks',Counter(g['n']for g in result))
if __name__=='__main__':
    for name in sys.argv[1:] or readlist():
        if '/' in name:process(name,True)
        else:
            for k in readlist():
                if k.startswith(name+'/'):process(k)
