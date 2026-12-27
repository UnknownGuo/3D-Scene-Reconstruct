from foundation import *
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from rhythm import local
from roofplanes import normalized
def slopes(U):
    xy=U[:,:2];z=U[:,2]
    dist,q=cKDTree(xy).query(xy,k=20)
    dx=np.concatenate([xy[q]-xy[:,None],np.ones((*q.shape,1))],2)
    y=z[q]-z[:,None];r=np.linalg.solve(dx.transpose(0,2,1)@dx,dx.transpose(0,2,1)@y[:,:,None]).squeeze(-1)
    err=np.abs((dx*r[:,None]).sum(-1)-y)
    return r[:,:2],np.quantile(err,.85,axis=1)
def peak(u,wt,d=.04,spacing=.55,threshold=.01):
    bins=np.arange(u.min()-.35,u.max()+.35,d)
    h=np.histogram(u,bins,weights=wt)[0]
    h=gaussian_filter1d(h.astype(float),.065/d)
    ids=find_peaks(h,distance=int(spacing/d),height=max(2,threshold*h.sum()))[0]
    return [(round(float(bins[j]+d*.5),2),round(float(h[j]),1)) for j in ids]
for s,k in [('plymouth','B095'),('plymouth','B090'),('plymouth','B097'),('plymouth','B147'),('village_farm','B082'),('village_farm','B083')]:
    d=ROOT/'batch'/s/'objects'/k;P=sh.from_geojson(load(d/'case.json')['roof']);X=np.load(d/'samples.npz')['U'];T=normalized(P,axes(P));xy=local(T,X);U=np.c_[xy,X[:,2]]
    r,e=slopes(U);z=U[:,2];m=np.linalg.norm(r,axis=1);good=(m>.14)&(m<.90)&(e<.10)
    ang=np.angle(np.exp(4j*np.arctan2(r[good,1],r[good,0])).sum())/4;rot=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
    r=r@rot;xy=xy@rot
    print(s,k,np.round(T['extent'],2),round(np.degrees(ang),2), 'slope',np.round(np.percentile(m[good],[20,50,80]),3))
    for axis in [0,1]:
        for sign in [1,-1]:
            mask=good&(sign*r[:,axis]>.16)&(abs(r[:,1-axis])<.085)
            sl=np.median(r[mask,axis]);d=z[mask]-sl*xy[mask,axis];print(axis,sign,round(sl,3),mask.sum(),peak(d,np.ones(len(d)))if mask.sum()else '-')
