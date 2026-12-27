from proof import *
from PIL import Image
p=Path(__file__).parent
cams=Cameras();cams.need_rgb=False
for k in sys.argv[1:]:
 a=p/(k+'fullmesh.npz');q=np.load(a)
 chosen=load('display_book.json')['entries'][k]
 c=load('inventory.json')[k];rows=cams.rows(c)
 row=next(r for r in rows if r['id']==chosen['frame'])
 cam,_=cams.read(row);h,w=cam['shape']
 ring=sh.get_coordinates(sh.segmentize(sh.from_geojson(c['roof']),.55))
 xyz=np.c_[ring,np.full(len(ring),c['z0'])]
 xy,z=project(cam,xyz)
 lo=xy[z>0].min(0);hi=xy[z>0].max(0)
 margin=np.maximum(.12*(hi-lo),20)
 x0,y0=np.maximum(0,np.floor(lo-margin).astype(int))
 x1,y1=np.minimum([w,h],np.ceil(hi+margin).astype(int))
 mat=cam['K'].copy();mat[:2,2]-=[x0,y0]
 cam=dict(cam,K=mat,shape=(y1-y0,x1-x0));unit=[(w,q[w+'_v'],q[w+'_f'])for w in ['roof','wall']]
 v=shaded(cam,unit,True);v.save(p/(k+'check.png'))
