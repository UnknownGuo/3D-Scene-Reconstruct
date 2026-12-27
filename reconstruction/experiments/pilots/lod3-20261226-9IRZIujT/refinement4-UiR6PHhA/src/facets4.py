"""Fit exterior apertures to actual vertical surfaces. No building-specific counts or coordinates."""
from physical4 import *
from heat4 import decline
from parts import window
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from survey import surface
from bases4 import base
import warnings,math
def median(arr,axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',category=RuntimeWarning)
        return np.nanmedian(arr,axis=axis)
def intervals(mask):
    j=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return zip(j[::2],j[1::2])
def floor_pitch(light,step,given):
    # Robust agreement of row intensity with its displaced copy. Restrict to physically credible storeys.
    n=len(light)
    good=np.isfinite(light)
    if good.sum()*step<5:return
    v=np.interp(np.arange(n),np.where(good)[0],light[good])
    high=gaussian_filter1d(v,.085/step)-gaussian_filter1d(v,1.27/step)
    opts=[]
    low=max(8,round(2.16/step),int(given*.68))
    hi=min(int(4.79/step),int(given*1.45),int(n/2.17))
    for shift in range(low,hi+1):
        cnt=good[:-shift]&good[shift:]
        if cnt.sum()<max(shift*.9,n*.28):continue
        x=high[:-shift][cnt];y=high[shift:][cnt]
        sim=(x@y)/max(1.e-7,length(x)*length(y))
        opts.append((sim-.18*abs(math.log(shift/given)),shift))
    if not opts:return
    score,lag=max(opts)
    if score<.31:return
    i=np.arange(n)
    # Fit subpixel pitch and phase jointly to prevent drift on the lower floors.
    best=None
    for pitch in np.arange(lag-1.,lag+1.02,.05):
        angle=i*2*np.pi/pitch
        z=np.sum(high[good]*np.exp(1j*angle[good]))
        amp=abs(z)*2/good.sum()
        phase=np.angle(-z)/(2*np.pi)%1*pitch
        if best is None or amp>best[0]:best=(amp,pitch,phase)
    amp,pitch,phase=best
    if amp<7:return
    # Threshold on the median cycle, so one shadowed or missing floor never fixes the window shape.
    k=np.arange(-round(pitch*.5),round(pitch*.5)+1)
    centers=np.arange(phase-pitch,n+pitch,pitch)
    a=np.rint(centers[:,None]+k).astype(int)
    block=light[a.clip(0,n-1)];block[(a<0)|(a>=n)]=np.nan
    model=median(block,0)
    valid=np.isfinite(model)
    if valid.mean()<.73:return
    med=gaussian_filter1d(np.interp(k,k[valid],model[valid]),.07/step)
    dark,bright=np.percentile(med,[12,85]);cut=dark+(bright-dark)*.53
    if bright-dark<17:return
    spans=[(a,b)for a,b in intervals(med<cut) if (b-a)>.18*pitch]
    if not spans:return
    i,j=max(spans,key=lambda ab:ab[1]-ab[0])
    ht=float((j-i))
    if not .26<ht/pitch<.83:return
    centers=centers+(k[i]+k[j-1])*.5
    centers=centers[(centers>.18*pitch)&(centers<n-.18*pitch)]
    if len(centers)<3:return
    return dict(pitch=pitch,amp=amp,contrast=bright-dark,phase=phase,height=ht,centers=centers,score=score)
class Wall:
    def __init__(self,q,i,h):
        self.q=q;self.side=i
        d=dict(np.load(q/('side%d.npz'%i)));self.step=float(d['step']);self.L=float(d['L']);self.T=float(d['T']);self.u=d['u'];self.n=d['normal']
        self.ids=d['ids'];self.valid=d['ids']>=0;self.H,self.W=self.ids.shape
        im=cv2.imread(str(q/('side%d.png'%i)));self.photo=im
        self.gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f');self.gray[~self.valid]=np.nan
        # Source photos used the companion solid. Recast on the wall triangles actually delivered.
        v=h['v'];f=h['f'][:int(h['wall_count'])]
        n=self.n;u=self.u
        D,face=surface(np.c_[(v@u-self.L)/self.step,(self.T-v[:,2])/self.step,1000-v@n],f,self.W,self.H)
        tri=v[f];N=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);N=N/np.maximum(length(N)[:,None],1e-10)
        self.mesh=tri;self.N=N;self.face=face
        usable=(face>=0)&(abs(N[face]@n)>.78)&(abs(N[face,2])<.035)
        self.wall=np.where(usable,1000-D,np.nan)
        self.lock=(abs(self.wall-d['depth'])<.135)&usable
    def host(self,rect,sparse=False):
        x,y,b,t=rect
        need(0<=x<b<=self.W and 0<=y<t<=self.H,'outside wall strip')
        valid=self.valid[y:t,x:b]&self.lock[y:t,x:b]
        frac=valid.mean()
        need(frac>=(.29 if sparse else .485),'occluded wall')
        ids=self.ids[y:t,x:b][valid]
        z=self.wall[y:t,x:b];faces=self.face[y:t,x:b]
        h,w=z.shape;Y,X=np.indices(z.shape)
        good=np.isfinite(z);need(good.mean()>=.915,'wall discontinuity')
        use=faces[good];Ns=self.N[use];Ns=Ns*np.sign(Ns@self.n)[:,None];m=unit(np.median(Ns,0))
        n=unit(np.r_[m[:2],0.])
        need(n@self.n>.82,'oblique wall')
        dx=-(n@self.u)/(n@self.n);offset=z-X*self.step*dx;depth=median(offset)
        inplane=abs(offset-depth)<.061
        need(inplane.mean()>=.939,'multiple wall depths')
        test=inplane[np.ix_([0,round((h-1)*.5),h-1],[0,round((w-1)*.5),w-1])]
        need(test.mean()>.88,'corner off host')
        p=(self.L+x*self.step)*self.u+depth*self.n+(self.T-t*self.step)*Z
        q=p+w*self.step*(self.u+self.n*dx)
        return p,q,h*self.step,n,dict(side=self.side,rect=[int(x),int(y),int(w),int(h)],visible=frac,frame_ids=np.unique(ids),host_faces=np.unique(use),
                   plane_mad_m=float(median(abs(offset-depth))),inplane_fraction=inplane.mean(),plane_normal=n)
    def group(self,o):
        x,y,b,t=np.rint(np.array(o['box'])*[self.W,self.H,self.W,self.H]/1000).astype(int)
        need(x>=0 and y>=0 and b<=self.W and t<=self.H and min(b-x,t-y)*self.step>.29,'bad group')
        need(o['confidence']>=62 and o['kind']in ('window','glazing','door','garage','balcony','shutter'),'non aperture')
        cols=int(np.clip(o['cols'],1,35));rows=int(np.clip(o['rows'],1,44))
        cell=(b-x)/cols;Ht=(t-y)/rows
        need(cell*self.step>.31 and Ht*self.step>.34,'tiny opening')
        rects=[]
        for col in range(cols):
            l=round(x+col*cell);r=round(x+(col+1)*cell)
            if rows>=3 and (t-y)*self.step>6.8 and o['kind']in ('window','balcony','glazing'):
                g=self.repeat(o,l,r,y,t,cell,Ht,col)
                if g:
                    rects+=g;continue
            for row in range(rows):
                a=round(y+row*Ht);d=round(y+(row+1)*Ht)
                try:
                    box,conf=self.single(o,l,r,a,d,cols,rows)
                    rects.append((box,dict(cell=[row,col],quality='edge_fit',contrast=conf)))
                except ValueError:pass
        return rects
    def repeat(self,o,l,r,y,t,W,H,col):
        margin=int(W*.10)
        patch=self.gray[y:t,l+margin:r-margin]
        if patch.size<1:return []
        valid=np.isfinite(patch);summary=median(patch,1);summary[np.mean(valid,1)<.36]=np.nan
        fit=floor_pitch(summary,self.step,H)
        if not fit:return []
        centers=fit['centers']+y;size=fit['height'];pitch=fit['pitch']
        margin=int(W*.18);x0=max(0,l-margin);x1=min(self.W,r+margin)
        def cut(cx,hh):
            a,d=max(0,round(cx-hh*.5)),min(self.H,round(cx+hh*.5))
            return self.gray[a:d,x0:x1]
        top=[median(cut(i,size*.76),axis=0)for i in centers]
        gap=[median(cut(i+pitch*.48,(pitch-size)*.46),axis=0)for i in centers[:-1]]
        lum=median(np.vstack(top),0);contrast=median(np.vstack(gap),0)-lum
        good=np.isfinite(contrast)
        if good.mean()<.47:return []
        contrast=np.nan_to_num(contrast)
        p=gaussian_filter1d(contrast,max(.8,.06/self.step))
        cutval=np.clip(.3*np.percentile(p[good],90),11,44)
        mask=p>cutval
        bridge=max(2,round(.265/self.step))
        runs=cv2.morphologyEx(mask.astype('u1').reshape(1,-1),cv2.MORPH_CLOSE,np.ones((1,bridge),'u1'))[0]>0
        boxes=[]
        for i,j in intervals(runs):
            if (j-i)*self.step<.41 or max(0,min(j+x0,r)-max(l,i+x0))<.51*(j-i):continue
            if (j-i)*self.step>11.6:continue
            x=x0+i;b=x0+j
            tests=[]
            for row,Y in enumerate(centers):
                a=round(Y-size*.5);d=round(Y+size*.5)
                if a<0 or d>self.H:tests.append(None);continue
                mat=self.gray[a:d,x:b];visible=np.isfinite(mat).mean()
                outside=np.r_[self.gray[max(0,a-round(pitch*.185)):a,x:b].ravel(),self.gray[d:min(self.H,d+round(pitch*.185)),x:b].ravel()]
                delta=median(outside)-median(mat)
                tests.append((int(a),int(d),delta,visible)if np.isfinite(delta)else None)
            confirmed=[v is not None and v[2]>max(10,.18*fit['contrast']) and v[3]>.53 for v in tests]
            if sum(confirmed)<max(3,len(centers)*.32):continue
            for row,v in enumerate(tests):
                if v is None:continue
                a,d,delta,visible=v
                if not confirmed[row] and not (row>0 and row+1<len(tests)and confirmed[row-1]and confirmed[row+1] and delta>3. and visible>.30):continue
                boxes.append(((x,a,b,d),dict(quality='repeat_supported'if confirmed[row]else 'pattern_completion',cell=[row,col],
                            period_m=pitch*self.step,period_correlation=fit['score'],matched=int(sum(confirmed)),slots=len(centers),contrast=delta)))
        return boxes
    def single(self,o,l,r,a,d,nx,ny):
        # Local contrast within a metric search box, using only pixels from actual facade cameras.
        W=r-l;H=d-a;s=self.step
        x=max(0,round(l-.18*W));y=max(0,round(a-.16*H));b=min(self.W,round(r+.18*W));t=min(self.H,round(d+.16*H))
        view=self.gray[y:t,x:b];valid=np.isfinite(view)
        need(valid.mean()>.31,'sparse')
        v=view[valid];low,hi=np.percentile(v,[13,79])
        need(hi-low>=18,'weak contrast')
        cut=np.clip(low+(hi-low)*.57,32,173)
        mask=(valid&(view<cut)).astype('u1')
        k=max(2,round(.115/s))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((k,k),'u1'))
        num,lab,st,centres=cv2.connectedComponentsWithStats(mask)
        c=[]
        for i in range(1,num):
            u,v,w,h,area=map(int,st[i])
            fill=area/(w*h);ax=x+u;ay=y+v
            if not (.38<w*s<7.8 and .42<h*s<5.7 and .18<w/h<7.):continue
            if area<.089*W*H or fill<.39 or w<.24*W or h<.24*H:continue
            offset=np.hypot((ax+w*.5-(l+r)*.5)/W,(ay+h*.5-(a+d)*.5)/H)
            if offset>.54:continue
            inside=median(view[v:v+h,u:u+w])
            other=median(view[(lab!=i)&valid])
            if not np.isfinite(other+inside) or other-inside<10:continue
            score=min(1.,area/(W*H))+.53*fill+.007*min(95,other-inside)-offset
            c.append((score,(ax,ay,ax+w,ay+h),other-inside))
        need(c,'indistinct silhouette')
        _,box,con=max(c)
        return box,con
