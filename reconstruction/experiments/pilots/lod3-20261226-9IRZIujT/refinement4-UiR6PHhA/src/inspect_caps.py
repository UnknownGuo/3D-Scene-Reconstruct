from registry4 import *
from pixelcheck import model
for key in sys.argv[1:]:
 site,b=key.split('/');base=ROOT/'batch'/site
 c=load(base/'inventory.json')[b];v,f,m,t=model(base,c,preview=True)
 v=np.array(v);T=v[f]
 n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);A=n[:,2]/2;yy=np.round(T[:,:,2].mean(1),3)
 h=(np.ptp(T[:,:,2],axis=1)<.0001)&(abs(A)>.000001)
 print(key,'z0',c['z0'],'m2',c['area'],'v',len(v),'f',len(f))
 for z in sorted(set(yy[h])):
    for mat in sorted(set(m[h])):
        for sign in (-1,1):
            k=h&(yy==z)&(m==mat)&(sign*A>0)
            if not k.any():continue
            p=sh.polygons(T[k,:,:2]);u=sh.union_all(p)
            print('flat',round(z,3),mat,sign,k.sum(),round(A[k].sum(),3),round(u.area,3),'length',round(u.length,3),u.geom_type)
