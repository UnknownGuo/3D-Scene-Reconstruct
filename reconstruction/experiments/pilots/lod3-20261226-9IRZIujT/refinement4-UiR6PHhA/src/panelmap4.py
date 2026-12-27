"""Metric resampling on individual roof planes. Image evidence beyond the LoD2.2
eave is retained for detecting clipped rows, never for inventing support."""
from roofplanes4 import *
from quick import gallery
from scipy.signal import find_peaks
def shaped(r):
    res=[]
    for tag in ('roof','discover','second'):
        for i,o in enumerate(load(r.q/(tag+'.json'))['objects']):
            if o.get('kind')!='pv_array' or len(o.get('box',[]))!=4 or o['confidence']<60:continue
            a=r.denorm(o['box']);poly=sh.box(*a)
            if poly.area<2.:continue
            res.append((tag+str(i),o,poly))
    return res
def candidates(r,h):
    readings=shaped(r)
    if not readings:return []
    seen=[];target=sh.union_all([b for _,_,b in readings])
    for row in planes(r,h):
        a=row['foot'];coef=row['coef']
        if a.area<3. or sh.intersection(a,target).area<2.35:continue
        p=sh.point_on_surface(a);pos=np.array([p.x,p.y])
        if float(r.roof(pos))>coef[:2]@pos+coef[2]+.035:continue
        if any(sh.intersection(a,b['foot']).area>.7*a.area for b in seen):continue
        row['proposals']=[dict(o,lineage=k)for k,o,x in readings if a.intersection(x).area>.26*x.area]
        row['expected']=a.intersection(target)
        if not row['proposals']:continue
        seen.append(row)
    return seen
class Map:
    def __init__(self,r,plane,step=.023):
        self.r=r
        poly=plane['foot'];cf=plane['coef']
        self.cf=cf;self.poly=poly
        if length(cf[:2])<.10:u=np.array([1.,0.]);v=left(u)
        elif abs(cf[0])>abs(cf[1]):
            u=unit(cf[:2])*np.sign(cf[0]);v=left(u)
        else:
            v=unit(cf[:2])*np.sign(cf[1]);u=-left(v)
        UU=np.r_[u,u@cf[:2]];VV=np.r_[v,v@cf[:2]]
        Y=unit(VV-UU*(UU@VV)/(UU@UU))
        self.mat=np.stack([unit(UU),Y],1)
        self.back=np.linalg.inv(self.mat[:2])
        x,y,b,h=plane['expected'].bounds
        local=np.array([[x,y],[x,h],[b,y],[b,h]])@self.back.T
        lo=local.min(0)-1.02;delta=local.max(0)+1.02-lo
        self.lo=lo;self.s=max(step,max(delta)/1100)
        self.w,self.h=map(int,np.ceil(delta/self.s))
        wp=np.r_[r.world(self.mat[:2]@lo),self.mat[2]@lo+cf[2]]
        self.origin=wp;self.U=np.r_[r.R@self.mat[:2,0],self.mat[2,0]];self.V=np.r_[r.R@self.mat[:2,1],self.mat[2,1]]
        self.N=unit(np.cross(self.U,self.V))
        if self.N[2]<0:self.N*=-1
        self.row=plane
    def to_world(self,xy):
        a=np.asarray(xy)*self.s
        return self.origin+self.U*a[...,0:1]+self.V*a[...,1:2]
    def sample(self,cams):
        frames=[]
        for row,C in cams:
            centre=self.to_world([self.w*.5,self.h*.5])
            n=unit(C['C']-centre);face=n@self.N
            if face<.51:continue
            H=C['K']@C['R']@np.stack((self.U*self.s,self.V*self.s,self.origin-C['C']),1)
            pix=(H@np.r_[self.w*.5,self.h*.5,1.])[2]
            if pix<=0:continue
            scale=C['K'][0,0]/pix
            B=cv2.warpPerspective(C['rgb'],H,(self.w,self.h),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
            valid=np.any(B>0,axis=2)
            if valid.mean()<.42:continue
            score=face**2*scale*(.28+.72*valid.mean())
            frames.append((score,row['i'],B))
        frames=sorted(frames,key=lambda f:-f[0])[:5]
        if not frames:return False
        self.frames=[f[1]for f in frames];self.images=np.stack([f[2]for f in frames])
        self.img=self.images[0].copy()
        for im in self.images[1:]:
            m=~(self.img>0).any(2);self.img[m]=im[m]
        return True
    def pix(self,xy):
        return (np.asarray(xy)@self.back.T-self.lo)/self.s
    def rings(self,polygon):
        return [self.pix(np.array(f.exterior.coords)).round().astype('i') for f in sh.get_parts(polygon)if f.area>.01]
    def meta(self):
        return dict(origin=self.origin,U=self.U,V=self.V,N=self.N,frame_ids=self.frames,step=self.s,shape=[self.h,self.w],
            proposals=self.row['proposals'],plane=self.cf)
def maps(r,h):
    p=candidates(r,h)
    if not p:return []
    cams=list(primary(r.q,False));M=[]
    for t in p:
        area=Map(r,t)
        if area.sample(cams):M.append(area)
    return M
def show(k):
    r=Roof(DATA/k);h=base(k);areas=maps(r,h)
    for i,m in enumerate(areas):
        img=m.img.copy();cv2.polylines(img,m.rings(m.poly),True,(3,220,255),2)
        cv2.polylines(img,m.rings(m.row['expected']),True,(225,210,66),1)
        cv2.imwrite(str(r.q/('plane%d.jpg'%i)),img)
        print(k,i,m.frames,m.w,m.h,np.round(m.cf,3))
if __name__=='__main__':
    for k in sys.argv[1:]:show(k)
