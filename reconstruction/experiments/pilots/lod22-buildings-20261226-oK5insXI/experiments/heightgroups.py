from perimeter import *
from scipy.ndimage import label
for site in ['tower','home','village']:
 os.chdir(ROOT/'runs'/site)
 X=np.load('perimeter.npz')['raw'];R=load('shape.json');T=R['T']
 P=sh.from_geojson(load('outline.json')['roof'])
 e=X[:,2]-structure.predict(R,X)
 m=(e>.34)&(e<1.65)&sh.intersects_xy(P.buffer(-.06),*X[:,:2].T)
 X=X[m];uv=local(T,X); d=.15;idx=np.rint(uv/d).astype(int)+40
 h=np.zeros(idx.max(0)+10,'i')
 np.add.at(h,tuple(idx.T),1)
 g,n=label(h>0,structure=np.ones((3,3)))
 j=g[tuple(idx.T)]
 print(site,len(X),n)
 for num in np.argsort(np.bincount(j))[::-1][:9]:
    q=X[j==num];y=uv[j==num]
    if len(q)<10:continue
    hi=np.quantile(q[:,2],.93);top=y[abs(q[:,2]-hi)<.069]
    print(num,len(q),np.round(np.quantile(q[:,2],[0,.25,.50,.75,.95,1]),2),np.round([y.min(0),y.max(0)],2).ravel(),len(top),np.round(np.ptp(top,axis=0),2) if len(top)>0 else '')
