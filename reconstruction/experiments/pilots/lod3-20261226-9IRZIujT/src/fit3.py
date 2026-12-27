"""Fuse image hypotheses with metric surfaces. Explicit reject log; no site or building overrides."""
from pathlib import Path
import json,cv2,sys,math
from foundation import load,save
from parts import *
from scipy.ndimage import distance_transform_edt
from scipy.signal import find_peaks
cv2.setNumThreads(1)
def check(x,why):
    if not x:raise ValueError(why)
def bounds(box,W,H):
    check(len(box)==4 and all(0<=x<=1000 for x in box),'invalid box')
    x,y,b,r=np.rint(np.array(box)*[W,H,W,H]/1000).astype(int)
    check(b-x>=3 and r-y>=3,'empty box')
    return x,y,b,r
def gridcount(profile,prior,length):
    z=profile;th=np.percentile(z,50)
    loc=find_peaks(z,prominence=max(14,.36*(np.percentile(z,98)-th)),distance=max(3,int(.17/length*len(z))))[0]
    loc=loc[z[loc]>th+.49*(np.percentile(z,99)-th)]
    g=np.r_[0,loc[(loc>.026*len(z))&(loc<.974*len(z))],len(z)]
    if len(g)>2 and np.std(np.diff(g))/np.mean(np.diff(g))<.19:return len(g)-1,'seams'
    return max(1,min(50,prior or round(length/1.35))),'visual_prior'
def pvfit(pic,box,step,cols,rows):
    x,y,b,r=box
    B,G,R=[u.astype(float) for u in cv2.split(pic)]
    mask=((B-R>10)&(G-R>1)&(R>25)).astype('u1')
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),'u1'))
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    cand=[]
    for c in contours:
        i,j,w,h=cv2.boundingRect(c);inter=max(0,min(i+w,b)-max(x,i))*max(0,min(j+h,r)-max(y,j))
        if inter<.33*(b-x)*(r-y) or cv2.contourArea(c)<.42*w*h:continue
        cand.append((inter,c))
    check(cand,'no coherent panel colour region')
    c=max(cand,key=lambda o:o[0])[1];pos,(w,h),deg=cv2.minAreaRect(c)
    if deg>45:w,h,deg=h,w,deg-90
    if deg< -45:w,h,deg=h,w,deg+90
    a=math.radians(deg);u=np.array([math.cos(a),math.sin(a)]);v=np.array([-u[1],u[0]])
    gray=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
    rect=cv2.getRectSubPix(cv2.warpAffine(gray,cv2.getRotationMatrix2D(pos,deg,1),gray.shape[::-1]),(int(w),int(h)),pos)
    nx,sx=gridcount(np.median(rect,0),cols,step*w);ny,sy=gridcount(np.median(rect,1),rows,step*h)
    check(.45<w*step/nx<3 and .45<h*step/ny<3.2,'uncertain module spacing')
    return np.array(pos),u,v,w*step,h*step,nx,ny,[sx,sy]
def module_mask(image,pos,u,v,w,l,nx,ny):
    # Inner sample grid ignores bright frame seams. Invalid host pixels do not
    # count against observed colour, but insufficient coverage still defers.
    B,G,R=[u.astype(float) for u in cv2.split(image)]
    blue=(B-R>10)&(G-R>1)&(R>25)
    valid=~((R==48)&(G==48)&(B==48))
    Y,X=np.mgrid[-.39:.40:.065,-.39:.40:.065]
    scores=np.zeros((ny,nx,2))
    for j in range(ny):
        for i in range(nx):
            pts=pos+u*(w*((i+.5+X[...,None])/nx-.5))+v*(l*((j+.5+Y[...,None])/ny-.5))
            x,y=np.rint(pts).astype(int).transpose(2,0,1)
            inside=(x>=0)&(x<image.shape[1])&(y>=0)&(y<image.shape[0])
            x=x.clip(0,image.shape[1]-1);y=y.clip(0,image.shape[0]-1)
            seen=valid[y,x]&inside
            scores[j,i]=[seen.mean(),(blue[y,x]&seen).sum()/max(1,seen.sum())]
    return ((scores[:,:,0]>=.38)&(scores[:,:,1]>=.55)),scores
class Fit:
    def __init__(self,dst):
        self.dst=dst;self.source=load(dst/'source.json');self.d=dict(np.load(dst/'surface.npz'))
        self.im=cv2.imread(str(dst/'roof.png'));self.R=self.d['R'];self.Z=self.d['Z'];self.h,self.w=self.Z.shape
        self.step=float(self.d['step']);self.lo=self.d['lo']
        self.nearest=distance_transform_edt(~np.isfinite(self.Z),return_distances=False,return_indices=True)
        self.outputs=[];self.rejects=[];self.claims=[]
        self.peaks=load(dst/'peaks.json')
    def ground(self,p):
        x,y=np.rint((p[:2]@self.R-self.lo)/self.step).astype(int)
        check(0<=x<self.w and 0<=y<self.h,'outside footprint')
        j,i=self.nearest[:,y,x]
        check(np.hypot(j-y,i-x)*self.step<.20,'no supporting surface')
        return float(self.Z[j,i])
    def at(self,q):
        return np.r_[(np.array(q)*self.step+self.lo)@self.R.T,0.]
    def direction(self,uv):return np.r_[np.array(uv)@self.R.T,0.]
    def submit(self,a):
        check(len(a.parts)>0,'no parts')
        obj=dict(id='E%03d'%(len(self.outputs)+1),kind=a.kind,evidence=a.evidence,parts=a.parts,contacts=a.contacts)
        self.outputs.append(obj)
    def roof(self,o,phase):
        k=o['kind'];check(o['confidence']>=55,'low visual confidence')
        check(k in ('pv_array','solar_thermal','tank','hvac','vent','chimney','duct','skylight'),'unsupported roof type')
        x,y,b,r=bounds(o['box'],self.w,self.h);pos=np.array([(x+b)*.5,(y+r)*.5])
        scale=self.step;w=(b-x)*scale;h=(r-y)*scale
        check(np.isfinite(self.Z[y:r,x:b]).mean()>.45,'insufficient host area')
        roi=self.d['chosen'][y:r,x:b]
        ev=dict(proposal=o,phase=phase,frame_ids=np.unique(roi[roi>=0]),type_source='inferred')
        a=Assembly(k,ev);U=self.direction([1,0]);V=self.direction([0,1])
        choices=[]
        for i,p in enumerate(self.peaks):
            i0,j0,i1,j1=p['box'];c=np.array([i0+i1,j0+j1])*.5
            tol=max(.30,min(.72,.55*max(w,h)))
            if (x-tol/scale<c[0]<b+tol/scale and y-tol/scale<c[1]<r+tol/scale):
                choices.append((norm(c-pos),i,c))
        peak=None
        if choices:
            _,idx,mid=min(choices,key=lambda z:z[0]);peak=self.peaks[idx]
        if k=='pv_array':
            pos,u,v,w,h,nx,ny,method=pvfit(self.im,(x,y,b,r),scale,o['cols'],o['rows'])
            ev['grid_source']=method;U=self.direction(u);V=self.direction(v)
            mask,scores=module_mask(self.im,pos,u,v,w/scale,h/scale,nx,ny)
            check(mask.mean()>=.5,'incoherent solar grid')
            ev['module_coverage_and_colour']=scores.round(3)
            panels(a,self.at(pos),U,V,w,h,nx,ny,self.ground,mask)
        elif k=='solar_thermal':
            check(peak is not None,'no corroborating depth peak')
            l,t,e,f=peak['box'];pw=(e-l)*scale;ph=(f-t)*scale
            check(.65<max(pw,ph)<3.45 and .15<peak['height']<3.6 and .42<min(w,h) and max(w,h)<4,'incompatible with one collector or support discontinuity')
            # Secondary crops frequently confuse round exhaust fans with tanks.
            if phase=='second':
                check(max(pw,ph)/min(pw,ph)>1.35 and o['confidence']>=75,'ambiguous heater in secondary views')
            edge=o.get('edge','top')
            # Use the concentration of depth above the host to anchor the cylinder, not the shadow.
            if edge in ('right','left'):
                U,V=V,U*(1 if edge=='left' else -1);pw,ph=ph,pw
            elif edge=='bottom':V=-V
            vv=V[:2]@self.R
            center=mid-vv*.19*ph/scale
            T=self.at(center);T[2]=peak['top']-np.clip(.115*pw,.14,.27)
            ev['peak']=peak;ev['height_source']='MVS + barrel prior'
            # Weak contrast and reflectance do not justify a measured tube count.
            count=int(np.clip(round(.86*pw/.083),7,36))
            heater(a,T,U,V,pw,max(.78,min(1.94,pw*.8)),self.ground,count)
            pos=center
        elif k=='duct':
            check(phase=='roof' and max(w,h)/min(w,h)>1.7 and min(w,h)<2.9,'ambiguous route')
            z=self.d['depth'][y:r,x:b];g=self.Z[y:r,x:b]
            ok=np.isfinite(g+z);check(ok.sum()>6 and np.mean((z-g)[ok]>.21)>.22,'weak duct depth')
            C=self.at(pos);top=np.nanpercentile(z[ok],83)
            machine(a,C,U,V,w,h,top,self.ground)
        else:
            check(peak is not None,'height not resolved')
            l,t,e,f=peak['box'];pw=(e-l)*scale;ph=(f-t)*scale
            check(.22<min(pw,ph) and max(pw,ph)<4.2 and max(w,h)<max(4.8,2.1*max(pw,ph)),'unit footprint mismatch')
            check(.12<peak['height']<4.6,'unreliable height')
            check(norm(mid-pos)*scale<max(.67,.61*max(w,h)),'proposal far from peak')
            check(k!='skylight','inclined skylight unresolved')
            pos=mid;w,h=pw,ph;ev['peak']=peak
            machine(a,self.at(pos),U,V,w,h,peak['top'],self.ground)
        if phase=='roof' and peak is not None and k not in ('pv_array','duct'):
            for item in self.outputs:
                q=item['evidence']
                if q['phase'] in ('second','geometric_rescan') and q.get('peak')==peak:
                    check(False,'same peak resolved by multi-view rescan')
        for loc,rad in self.claims:
            check(norm(pos-loc)*scale>.42*min(rad,min(w,h)),'duplicate support')
        self.submit(a);self.claims.append((pos,min(w,h)))
    def walls(self,o):
        check(o['kind'] in ('window','door') and o['confidence']>=62,'unresolved wall type')
        atlas=cv2.imread(str(self.dst/'walls.png'));H,W=atlas.shape[:2];x,y,b,r=bounds(o['box'],W,H)
        facades=load(self.dst/'facades.json');side=next((s for s in facades if s['y']>=0 and s['y']<=(y+r)*.5<s['y']+s['h']),None)
        check(side is not None,'wall strip absent')
        y-=side['y'];r-=side['y'];w=side['w'];h=side['h'];x=max(x,0);b=min(w,b);r=min(h,r);y=max(0,y)
        check(b-x>4 and r-y>4,'unlocalized')
        d=dict(np.load(self.dst/('side%d.npz'%side['i'])));L=d['L'];T=d['T'];u=d['u'];n=d['normal'];step=float(d['step'])
        im=cv2.imread(str(self.dst/('side%d.png'%side['i'])),0)
        # Fit each opening separately. A row of windows often has an irregular span.
        nx=max(1,min(o['cols'],22));ny=max(1,min(o['rows'],16));a0=len(self.outputs)
        dx=(b-x)/nx;dy=(r-y)/ny
        for row in range(ny):
          for col in range(nx):
            cx=x+dx*(col+.5);cy=y+dy*(row+.5)
            a=max(0,int(cx-dx*.62));aa=min(w,int(cx+dx*.62));t=max(0,int(cy-dy*.59));tt=min(h,int(cy+dy*.59))
            valid=(d['ids'][t:tt,a:aa]>=0)
            if valid.mean()<.32:continue
            gray=im[t:tt,a:aa]
            cut=min(117,np.percentile(gray[valid],74)-10)
            dark=((gray<cut)&valid).astype('u1')
            q=cv2.morphologyEx(dark,cv2.MORPH_CLOSE,np.ones((3,3),'u1'))
            stats=cv2.connectedComponentsWithStats(q)[2][1:]
            rects=[]
            for l,j,A,B,S in stats:
                if S<.1*dx*dy or S<.33*A*B or not (.35<A*step<4.5 and .36<B*step<3.9):continue
                rects.append((S/(1+abs((a+l+A/2-cx)/dx)),l+a,j+t,A,B))
            if not rects:continue
            _,l,j,A,B=max(rects)
            ids=d['ids'][j:j+B,l:l+A];mask=ids>=0;z=d['depth'][j:j+B,l:l+A][mask]
            if mask.mean()<.58 or np.ptp(np.percentile(z,[5,95]))>.16:continue
            p=(L+l*step)*u+np.median(z)*n+(T-(j+B)*step)*Z
            if any(s==side['i'] and min(l+A,e)>max(l,c) and min(j+B,f)>max(j,t0) for s,c,t0,e,f in self.win):continue
            self.win.append((side['i'],l,j,l+A,j+B))
            ev=dict(proposal=o,phase='facade',side=side['i'],rect=[l,j,A,B],frame_ids=np.unique(ids[mask]),type_source='inferred',recess='external frame only')
            a1=Assembly(o['kind'],ev)
            window(a1,p,p+A*step*u,B*step,n,1 if o['kind']=='door' else max(1,round(A*step/.86)),o['kind']=='door')
            self.submit(a1)
        check(len(self.outputs)>a0,'no stable dark aperture on one plane')
    def run(self):
        self.win=[]
        for r in load(self.dst/'bands.json'):
            a=Assembly('clerestory',dict(phase='strip',host=r,type_source='material + vertical surface',frame_ids=r['views']))
            window(a,np.array(r['p']),np.array(r['q']),r['height'],np.array(r['normal']),r['cols'])
            self.submit(a)
        from reconcile import reconcile
        for proposal in reconcile(self,load(self.dst/'second.json')['objects'],load(self.dst/'roof.json')['objects']):
            try:self.roof(proposal,'geometric_rescan')
            except ValueError as error:self.rejects.append(dict(phase='geometric_rescan',proposal=proposal,reason=str(error)))
        for source in ('roof','second','walls'):
            path=self.dst/(source+'.json')
            if not path.is_file():
                if source=='walls' and not (self.dst/'walls.png').exists():continue
                raise RuntimeError('missing survey: '+str(path))
            for o in load(path)['objects']:
                try:
                    if source=='walls':self.walls(o)
                    else:self.roof(o,source)
                except ValueError as e:self.rejects.append(dict(phase=source,proposal=o,reason=str(e)))
        result=dict(site=self.source['site'],building=self.source['bid'],objects=self.outputs,rejected=self.rejects,independent_acceptance=False)
        save(self.dst/'fit3.json',result)
        from collections import Counter
        print(self.dst.name,Counter(o['kind']for o in self.outputs),len(self.rejects),'rejected')
if __name__=='__main__':Fit(Path(sys.argv[1])).run()
