from partition_precision import *
from join_policy import Scene,bundles
from registered import Cameras
I=load('inventory.json');db=bundles(src(load('scene.json')['coarse']));prior=Scene(db,0);scene=Scene(db,0);cams=Cameras()
for k in sys.argv[1:]:
    hits=prior.contacts(k,prior.bodies[k]);T,r=retest(I[k],I,db,scene,cams,hits)
    print(k,r['status'],str(r['trials'])[:450],r.get('max_hausdorff_m'),{a:np.round([x[k]['pct30'] for k in ('display','seam')],2)for a,x in r.get('depth',{}).items()},flush=True)
    if T is not None:scene.put(k,T)
