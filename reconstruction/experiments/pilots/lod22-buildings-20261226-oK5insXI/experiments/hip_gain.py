from hipset import *
import structure
from scipy.interpolate import LinearNDInterpolator
for s,keys in [('plymouth',['B095','B090','B097','B098','B100','B093','B147','B067']),('village_farm',['B082','B069','B083','B084','B053','B033','B036'])]:
 for k in keys:
    d=ROOT/'batch'/s/'objects'/k;P=sh.from_geojson(load(d/'case.json')['roof']);X=np.load(d/'samples.npz')['U'];F=fold(X)
    out=[]
    for i in range(3):
        U=X[F!=i];V=X[F==i]
        if s=='plymouth'and k!='B067':
            R=learn(P,U);H=predict(R,U);h=predict(R,V)
        else:
            R=load(d/('fit_fold%d.json'%i));H=structure.predict(R,U);h=structure.predict(R,V)
        b=U[:,2]-H
        dist,idx=cKDTree(U[:,:2]).query(V[:,:2],k=16)
        w=np.exp(-3*(dist**2-dist[:,0,None]**2))/(dist+.01)
        avg=lambda v:(v[idx]*w).sum(1)/w.sum(1)
        y=avg(U[:,2]);z=h+avg(b)
        a=LinearNDInterpolator(U[:,:2],np.c_[U[:,2],b])(V[:,:2])
        a0=np.where(np.isfinite(a[:,0]),a[:,0],y);a1=np.where(np.isfinite(a[:,1]),a[:,1]+h,z)
        h1=h+np.median(b[idx[:,:7]],1)
        ans=np.stack([h,h1,y,z,a0,a1],1)
        out.append(abs(ans-V[:,2,None]))
    print(s,k,'p90',np.quantile(np.vstack(out),.9,axis=0).round(3),'pct',np.mean(np.vstack(out)<.3,axis=0).round(3),flush=True)
