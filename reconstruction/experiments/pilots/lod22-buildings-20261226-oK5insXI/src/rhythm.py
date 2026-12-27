"""Learn dominant roof directions, valleys and repeat intervals from training samples only."""
from foundation import *
from scipy.ndimage import gaussian_filter1d as smooth, gaussian_filter, median_filter
from scipy.signal import find_peaks
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
def binmed(x,z,m,q=.5):
    k=np.rint(x).astype(int).clip(0,m-1)
    order=np.lexsort((z,k));k=k[order]
    start=np.r_[0,np.flatnonzero(np.diff(k))+1];cnt=np.diff(np.r_[start,len(k)])
    a=order[start+np.rint(q*(cnt-1)).astype(int)]
    return np.interp(np.arange(m),k[start],z[a])
def rotate(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])
def frame(P,X):
    U=axes(P)
    c=sh.get_coordinates(P)
    def fit(R,x,z):
        box=c@R; box-=box.min(0); W,H=box.max(0)
        d=.15;y=x[:,1]/d
        pred=binmed(y,z,int(H/d)+2,.38)
        err=abs(z-np.interp(y,np.arange(len(pred)),pred))
        good=(x[:,0]>1.2)&(x[:,0]<W-1.2)&(x[:,1]>1.2)&(x[:,1]<H-1.2)
        return np.minimum(err[good],.4).mean()
    sub=X[::max(1,len(X)//22000)]
    def loss(angle):
        R=U@rotate(angle)
        return fit(R,sub[:,:2]@R-(c@R).min(0),sub[:,2])
    values=np.arange(-.04,.041,.005)
    candidates=[0,np.pi/2]
    center=min(candidates,key=loss)
    scores=[loss(center+a) for a in values]
    best=values[np.argmin(scores)]+center
    ref=minimize_scalar(loss,method='bounded',bounds=(best-.006,best+.006),options={'xatol':.00012})
    angle=ref.x if ref.fun<loss(center)*.99 else center
    R=U@rotate(angle);q=c@R
    return dict(R=R,lo=q.min(0),extent=np.ptp(q,axis=0),angle=angle,loss=ref.fun)
def local(T,x):return x[:,:2]@np.asarray(T["R"])-T["lo"]
def back(T,x):return (x+T['lo'])@np.asarray(T['R']).T
def trend(T,X,d=.10):
    # Robust additive cross and along-bay profiles. Refit on non-protruding samples to limit bias.
    u,v=local(T,X).T;z=X[:,2];W,H=T['extent']
    ax=np.arange(0,W+d,d);ay=np.arange(0,H+d,d)
    inside=(u>1.25)&(u<W-1.25)&(v>1.35)&(v<H-1.35)
    good=inside.copy()
    a=np.zeros(len(ax))
    for t in range(5):
        b=binmed(v[good]/d,(z-np.interp(u,ax,a))[good],len(ay),.26 if t==0 else .45)
        b=smooth(b,.115/d)
        err=z-np.interp(v,ay,b)
        a=smooth(binmed(u[good]/d,err[good],len(ax)),1.45/d)
        resid=err-np.interp(u,ax,a)
        good=inside&(abs(resid)<(.37 if not t else .26))
    pk,info=find_peaks(-b,prominence=.29,distance=int(1.7/d))
    return dict(u=ax,v=ay,along=a,cross=b,r=resid,troughs=ay[pk],peak_prom=info['prominences'])
def gridmask(T,X,r,step=.15):
    W,H=T['extent'];u,v=local(T,X).T
    w,h=np.ceil(np.array([W,H])/step).astype(int)+3
    def grid(m):
        k=np.round(u[m]/step).astype(int)+w*np.round(v[m]/step).astype(int)
        return np.bincount(k,minlength=w*h).reshape(h,w)
    den=gaussian_filter(grid(np.ones(len(X),bool)).astype(float),.28/step)
    pos=gaussian_filter(grid(r>.52).astype(float),.28/step)
    score=pos/np.maximum(.03,den)
    return score,den
if __name__=='__main__':
    import cv2
    case,j,A=runtime();P=sh.from_geojson(case['roof'])
    for f in [-1,0,1,2]:
        u=A['U'][A['fold']!=f]
        T=frame(P,u);p=trend(T,u)
        print(f,'angle',round(np.degrees(T['angle']),3),'size',np.round(T['extent'],3),'troughs',p['troughs'].round(2),'res',np.round(np.percentile(abs(p['r']),[50,65,70,75,90]),3))
        if f!=-1:continue
        print('b every 0.25',p['cross'][:150:2].round(2))
        s,d=gridmask(T,u,p['r']);c,l,st,ctr=cv2.connectedComponentsWithStats((s>.48).astype('uint8'))
        print('comps',np.round(st[1:][st[1:,4]>70,:4]*.15,1))
        cv2.imwrite('relief.png',cv2.resize(cv2.applyColorMap((s*255).astype('uint8'),cv2.COLORMAP_TURBO)[::-1],None,fx=2,fy=2))
