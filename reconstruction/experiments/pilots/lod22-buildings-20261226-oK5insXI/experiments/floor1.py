from hypothesis import *
from meshcraft import wall_loop
from join_policy import face,tri,Scene,self_count
from audit import bundles
import sys
db=bundles(src(load('scene.json')['coarse']));scene=Scene(db,0)
for k in sys.argv[1:]:
 d=Path('objects')/k;c=load(d/'case.json')
 a=np.load(d/'adaptive/geometry.npz');v,f=face(a,'wall');r=v[wall_loop(v,f)];W=sh.Polygon(r[:,:2])
 print(k,'W',len(r),'min step',np.linalg.norm(np.diff(np.array(W.exterior.coords),axis=0),axis=1).min(),'cap',r[0,2],flush=True)
 for eps in [.0001,.00025,.0005]:
    try:
        wall,al=underside(W,r[0,2],c['base'],eps);roof=face(a,'roof')
        unit=solid(wall,roof);t=np.vstack([tri(wall),tri(roof)])
        hit=scene.contacts(k,t);s=self_count(t)
        print(k,eps,unit['min_area_m2'],s,hit,al['max_corrected_m'],flush=True)
        if not s and not hit:break
    except Exception as e:print(k,eps,'err',str(e)[:130],flush=True)
