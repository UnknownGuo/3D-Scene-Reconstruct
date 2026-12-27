from hypothesis import *
from meshcraft import wall_loop
from join_policy import face
import inspect,sys
s=inspect.getsource(underside)
s=s.replace("need(np.all(projected>0) and abs(projected.sum()-W.area)<.001*W.length,'projected floor changed')","print('proj', projected.min(),float(projected.sum()-W.area),sum(projected<=0),len(projected),a[np.argmin(projected)])")
exec(s)
for k in sys.argv[1:]:
 d=Path('objects')/k;c=load(d/'case.json')
 a=np.load(d/'adaptive/geometry.npz');v,f=face(a,'wall');r=v[wall_loop(v,f)];W=sh.Polygon(r[:,:2])
 try:
    wall,al=underside(W,float(r[0,2]),c['base'],.0001)
    print(solid(wall,face(a,'roof')))
 except Exception as e:print('err',str(e)[:120])
