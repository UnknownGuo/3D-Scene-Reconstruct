"""Preflight a larger domain in unchanged metric XY with frozen objects, independently of buildings."""
import base,sys
from base import E,P,SITES,np,sha,dump,load,exchange,Path
folder=Path(sys.argv[1])
base.TERRAIN=(P/folder).resolve()
out=(E/'qa'/sys.argv[2]).resolve()
assert out.parent==E/'qa'and not out.exists()and base.TERRAIN.is_relative_to(P/'terrain')
from verify_all import Actual,Surface,stats
prior=E/'runs/dual03_min'
def preflight(site):
 H=Actual(site)
 h0=Surface(site,P/'terrain/out')
 old=np.array(h0.bounds);current=np.array(H.bounds)
 extension=([1,1,-1,-1]*(old-current))
 sides=extension/H.step;assert np.allclose(sides,sides.round()) and np.min(sides)>=0.
 a,b,c,d=sides.round().astype(int)
 assert np.array_equal(np.array(H.shape)-[b+d,a+c],h0.shape)
 y,x=np.mgrid[0:h0.shape[0]:7,0:h0.shape[1]:7]
 i=x.ravel();j=y.ravel()
 q=np.column_stack((i,j))*h0.step+h0.origin+np.array([.125,.375])
 fixed=(np.column_stack((i+a,j+b))*H.step+H.origin+np.array([.125,.375]))
 assert np.array_equal(q,fixed)
 z=H(q);assert np.isfinite(z).all()
 H0=H.horizontal.reshape(*H.shape,2,3);v=H.vertices[H0[j+b,i+a,1]]
 assert np.array_equal(v[:,0,:2].astype(float)+[.125,.375],q)
 assert np.max(abs((v[:,:,2]*np.array([.25,.25,.5])).sum(1)-z))<1.e-7
 touches=[];uncovered=[];overhang=[];wider=[];beyond=[]
 for r in load(prior/'out'/site/'ready.json')['objects']:
  if r['kind']!='canopy':continue
  p=prior/'out'/site/(r['id']+'.npz')
  assert sha(p)==r['sha256']
  t=exchange.read(p,True);v=t['v'].astype('f').astype(float)
  if np.isnan(h0(v[:,:2])).any():overhang.append(r['id'])
  if np.isnan(H(v[:,:2])).any():uncovered.append(r['id'])
  if r['id']in overhang:
   xy=v[:,:2];missing=np.isnan(h0(xy))
   marks=H.query(xy[missing])
   assert all(marks['evidence']=='placeholder') and all(marks['group']==13)
   gap=H.local(v[t['f']])
   wider.append(dict(id=r['id'],new_terrain_m=gap,extension_vertices=int(missing.sum())))
   if not 2<=gap<=3:beyond.append(r['id'])
 assert not uncovered
 car_diff=[];old_data=load(prior/'qa'/(site+'_cars.json'))['cars']
 for item in old_data.values():
  for point in np.asarray(item['contacts']):
   z1=H.at_raw(point);z0=h0(point[:2]);z2=H(point[:2])
   assert z1 is not None and abs(z1-z2)<.000001
   touches.append(float(z1-z0));car_diff.append(float(point[2]-z1))
 return dict(pre=old,post=current,added_xyxy=[int(a),int(b),int(c),int(d)],origin=H.origin,shape=H.shape,
   same_metric_checks=len(q),max_xy_drift_m=float(abs(q-fixed).max()),old_contacts=stats(car_diff),
   ground_delta_at_old_contacts_m=stats(touches),previously_outside=overhang,still_outside=uncovered,
   new_clearance_outside_band=beyond,recovered=wider,terrain_sha=H.version)
result={}
for s in SITES:
 result[s]=d=preflight(s)
 print(s,d['shape'],d['added_xyxy'],'contact delta',d['ground_delta_at_old_contacts_m'],'recovered',len(d['recovered']),'new review',d['new_clearance_outside_band'],flush=True)
dump(out,result)
