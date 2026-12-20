"""Post-export checks. No changes to Blender files, evidence or surface."""
from core import *
from transport import ring as road_ring
from t12_evidence import lib
from PIL import ImageDraw
def occupancy(t,win):
 w,h=win['size']
 A=np.asarray(win['projection'])
 assert win['ortho']=='ORTHO' and np.allclose(A[3],[0,0,0,1])
 xyz=t.reshape(-1,3)@A[:3,:3].T+A[:3,3]
 xyz=(xyz+1)*[w/2,h/2,1]
 geo=np.ascontiguousarray(xyz,'d');col=np.zeros((len(t),3),'u1');buf=np.zeros((h,w,3),'u1');dep=np.full((h,w),1e8,'f')
 lib.raster(len(t),w,h,geo.ctypes.data,col.ctypes.data,dep.ctypes.data,buf.ctypes.data)
 return dep<1e7
def run(s):
 out=base(s)/'v5-01p';a=np.load(out/'land.npz');H,W=a['src'].shape
 ui=load(out/'V5.ui.json')['0'];c=load(out/'compare.json')['summary']
 e=np.load(out/'plane.npz')['e'];z=c['reference_z']
 xy=cellxy(e,np.zeros(2));m=np.c_[xy,np.full(len(xy),z)]
 corners=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])*.25
 footprint=(m[:,None]+corners)[...,[[0,1,2],[0,2,3]],:].reshape(-1,3,3)
 mask=occupancy(footprint,ui);assert mask.any()
 mat=np.load(out/'render.npz');T=mat['xyz']
 r=dict(pixels=mask.sum())
 for name,tri in [('old',np.load(work(s)/'legacy_masks/triangles.npz')['xyz']),('v5',T),('off',T[~np.isin(mat['layer'],[7,8])])]:
  r[name]=float((mask&~occupancy(tri,ui)).sum()/mask.sum())
 assert r['off']>=r['v5']
 cases=load(P/'configs/v5/review.json')[s]
 inv=[q for q in load(out/'inventory.json') if q['status']!='candidate']
 polygons={q['id']:sh.from_geojson(q['polygon']) for q in inv if q['cls']=='building'}
 def point(u,v):return np.array([u+.5,H-v-.5])*.5
 rows={}
 for name in ['primary','cropped_or_uncertain','road','parking','crown_belt','water_review','pond_area','cultivated']:
  rows[name]=[]
  for u,v in cases.get(name,[]):
   pos=point(u,v);pt=sh.Point(pos)
   row=dict(uv=[u,v],buildings=[k for k,p in polygons.items() if p.covers(pt)],surface=int(a['src'][H-1-v,u]),water=int(a['w'][H-1-v,u]),label=int(a['cls'][H-1-v,u]))
   for kind in ['tree','vehicle']:
    row[kind]=min((np.linalg.norm(pos-q['center']) for q in inv if q['cls']==kind),default=None)
   rows[name].append(row)
 primary=[q['buildings'] for q in rows['primary']]
 # Project final wheels to measured depth after all rigid adjustments, including every review vehicle.
 d,mp,_,dp,fs=geo(s);o,shape=properties(rect(s));wheels={};elev={};sources=Counter()
 veh=[q for q in inv if q['cls']=='vehicle'];support=(a['src']==1)&(a['cls']==2);yx=np.argwhere(support);xy=cellxy(support,np.zeros(2));tree=cKDTree(xy)
 for q in veh:
  p=np.asarray(q['center']);R=np.asarray(q['R']);h=q['bottom'];k=q['id']
  w=np.load(P/'assets/vehicles'/(q['template']+'.npz'))['contacts']@(R*q.get('template_scale',[1,1,1])).T+np.r_[p,h]
  wheels[k]=w+np.r_[o,0]
  idx=tuple(np.floor(w[:,:2]*2).astype(int).T[::-1]);sources.update(a['src'][idx].tolist())
  ring=np.array(tree.query_ball_point(p,8.),int)
  ring=ring[np.linalg.norm(xy[ring]-p,axis=1)>=3.]
  loc=xy[ring]-p;D=a['h'][tuple(yx[ring].T)]
  slope=-R[:2,2]/R[2,2];res=D-loc@slope-h
  theta=np.arctan2(loc[:,0],loc[:,1])
  ok=len(res)>=12 and len(np.unique(np.floor((theta+np.pi)*4/np.pi)))>=4
  elev[k]=dict(n=len(res),ring=float(np.median(res)) if ok else None,visible=0,views=0)
 if wheels:
  allw=np.vstack(list(wheels.values()))
  for n,f in fs.items():
   uv,z,ok=project(allw,f);i=np.flatnonzero(ok)
   if not len(i):continue
   x,y=uv[i].astype(int).T;ds=depth(dp/(n+'.geometric.bin'))[y,x];err=ds-z[i]
   # Reject missing/occluded rays. Agreement is not proof of a visible wheel.
   observable=np.zeros(len(z),bool);observable[i]=(ds>0)&(err>=-.2)
   close=np.zeros(len(z),bool);close[i]=(ds>0)&(abs(err)<=.2)
   for j,k in enumerate(wheels):
    sl=slice(j*4,j*4+4);elev[k]['visible']+=int(observable[sl].sum()>=2)
    elev[k]['views']+=int(close[sl].sum()>=2)
 ground=dict(ring_abs_gt20=sum(x['ring'] is not None and abs(x['ring'])>.2 for x in elev.values()),no_ring=sum(x['ring'] is None for x in elev.values()),two_views=sum(x['views']>=2 for x in elev.values()),sources=dict(sources),n=len(elev))
 t=[q for q in inv if q['cls']=='tree']
 extra=dict(crest=None,tree_span_upper=max([2*max(q['radii']) for q in t] or [0]),groups=len(set(q['parent_patch'] for q in t)),clipped=sum(q['cls']=='building' and q['clipped'] for q in inv))
 if 'crest_line_from_south' in cases:
  x,y=cases['crest_line_from_south'];w=a['w'][2*x:2*y]
  extra['crest']=dict(n=w.size,wet=(w>0).sum(),ph=(w==4).sum())
 print(s,r,primary,ground,extra,flush=True)
 br=dict(a)
 strict=road_ring(dict(br,cls=np.where(a['road_direct'],2,0)),veh)
 classic=road_ring(dict(np.load(out/'land.precolor.npz')),veh)
 def stats(x):
  return dict(n=len(x),no_ring=sum(k is None for k in x.values()),over=sum(k is not None and abs(k)>.2 for k in x.values()),per_vehicle=x)
 save(out/'audit.json',dict(direct=stats(strict),prior=stats(classic),viewport=r,landmarks=rows,primary=primary,ground=ground,checks=elev,extra=extra))
if __name__=='__main__':
 for s in sys.argv[1:] or sites:run(s)
