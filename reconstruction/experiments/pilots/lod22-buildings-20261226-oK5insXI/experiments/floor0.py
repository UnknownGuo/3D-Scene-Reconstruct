from hypothesis import *
from meshcraft import wall_loop
from join_policy import face
import inspect,sys
s=inspect.getsource(underside)
s=s.replace("need(np.all([len(np.unique(t,axis=0))<3 for t in bad]),'non-collapsed floor face')","print('zero',len(bad),'3 unique',sum(len(np.unique(t,axis=0))==3 for t in bad));print(next((t for t in bad if len(np.unique(t,axis=0))==3),'-'))")
exec(s)
for k in sys.argv[1:]:
 d=Path('objects')/k;c=load(d/'case.json')
 a=np.load(d/'adaptive/geometry.npz');v,f=face(a,'wall');r=v[wall_loop(v,f)];W=sh.Polygon(r[:,:2])
 print(k,'W',len(r),'min step',np.linalg.norm(np.diff(np.array(W.exterior.coords),axis=0),axis=1).min(),'cap',r[0,2])
 try:
    wall,al=underside(W,r[0,2],c['base'])
    print(solid(wall,face(a,'roof')))
 except Exception as e:print('err',str(e)[:120])
