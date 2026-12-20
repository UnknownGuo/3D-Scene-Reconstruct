from core import *
from roof import refine
from operators import split,regularize
from types import SimpleNamespace
import trimesh
def multis(poly):
 for p in sh.get_parts(poly):
  if p.geom_type=='Polygon' and p.area>.05:yield p
def ringmask(m,tol):
 cs,links=cv2.findContours(m.astype('u1'),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
 if links is None:return []
 rings=[]
 for i,c in enumerate(cs):
  if links[0,i,3]>=0 or len(c)<3:continue
  holes=[];j=links[0,i,2]
  while j>=0:
   if cv2.contourArea(cs[j])>80:holes.append((cs[j].reshape(-1,2)+.5)*.5)
   j=links[0,j,0]
  p=sh.Polygon((c.reshape(-1,2)+.5)*.5,holes).buffer(0).buffer(.25,join_style='mitre',mitre_limit=1.5).simplify(tol)
  for a in multis(p):
   if a.area<6:continue
   a=regularize(a,tol)
   rings.append(a)
 return rings
def raster(p,shape):
 m=np.zeros(shape,'u1')
 if p.is_empty:return m.astype(bool)
 for a in multis(p):
  for j,r in enumerate([a.exterior,*a.interiors]):
   cv2.fillPoly(m,[np.rint(np.array(r.coords)*2-.5).astype('i')],1 if j==0 else 0)
 return m>0
def grow(a,r):return ndi.binary_dilation(a,disk(r))
def close(a,r):
 t=np.pad(a,r)
 return ndi.binary_closing(t,disk(r))[r:-r,r:-r]
def data(s):
 out=folder(s);d=dict(np.load(out/'grid.npz'));land=dict(np.load(out/'land.npz'));r=land['r']
 aux=d['aux']/255.;vt=d['vote']
 if (out/'evidence.npz').exists():
  vt=np.load(out/'evidence.npz')['per']/np.maximum(d['num'][:,:,None],1)
 return d,land,np.maximum(aux,vt)
def buildings(s,d,a,m):
 r=a['r'];dtm=a['dtm'];z=a['z'];rgb=d['rgb'].astype('f');H,W=r.shape
 green=(rgb[:,:,1]>rgb[:,:,0]*1.02)&(rgb[:,:,1]>rgb[:,:,2]*1.12)
 solid=(a['w']==0)&~a['ambig']
 points=np.load(work(s)/'legacy_masks/votes.npz')['xyz']-np.r_[properties(rect(s))[0],0]
 built=np.zeros_like(solid);seen=sh.Polygon();obs=[];failed=[]
 score=m[:,:,0];wood=m[:,:,2]
 for band in [14,2.8]:
  tall=band>=14
  if tall:core=solid&(r>band)&(r<170)&~(green&(wood>.55))
  else:core=solid&(r>band)&(r<18)&(score>.25)&~(green|(wood>.45))&~grow(built,4)
  # Reject isolated fragments before grouping. Cut neighbouring low roofs at narrow saddles.
  seed=keep(core,2 if tall else 4)
  shape=close(seed,8 if tall else 2)
  mark=ndi.binary_opening(shape,disk(2))
  if tall:labels,n=ndi.label(mark)
  else:
   dist=ndi.distance_transform_edt(mark);sig=ndi.gaussian_filter(np.clip(r,0,12)*core,1.5)
   labels=split(SimpleNamespace(shape=r.shape,s=.5),.5*sig+dist*.45,mark,5.)
  for k,sl in enumerate(ndi.find_objects(labels),1):
   if sl is None or (labels[sl]==k).sum()<60:continue
   mask=labels==k;hi=mask&core
   if hi.sum()<45:continue
   roof=z[hi];support=score[hi].mean();height=np.percentile(roof,73);flat=(abs(roof-height)<1.75).mean()
   if support<.25 or (flat<.32 and not tall):continue
   pts=cellxy(hi,[0,0]);box=sh.MultiPoint(pts).minimum_rotated_rectangle.buffer(.25,join_style='mitre')
   if box.area<19:continue
   pp=ringmask(mask,1.25 if tall else .72)
   if not pp:continue
   p=max(pp,key=lambda v:v.area)
   occ=p.area/box.area
   if not len(p.interiors) and (occ>.83 or (tall and occ>.47)):p=box
   if tall and occ<.47 and not len(p.interiors):p=p.convex_hull.simplify(1.3)
   if p.area<17 or 2*p.area/max(p.length,1)<1.2:continue
   p=p.intersection(sh.box(0,0,W*.5,H*.5)).difference(seen)
   if p.is_empty:continue
   p=max(multis(p),key=lambda v:v.area,default=None)
   if p is None or p.area<17:continue
   mm=raster(p,r.shape);inside=(mm&(a['src']==1)&(r<.75)).sum()/max(1,mm.sum())
   if (mm&(a['w']>0)).any() or inside>.27:continue
   # Retain through-gaps where ground is actually seen. No automatic solidification of courtyards.
   yard=ndi.binary_opening(mm&((a['src']==1)|(a['src']==3)),disk(2))
   if yard.sum()>50 and not tall:
    cuts=ringmask(yard,.5)
    if cuts:
     t=p.difference(sh.union_all(cuts))
     if t.geom_type=='Polygon' and t.is_valid and t.area>p.area*.72:p=t;mm=raster(p,r.shape)
   ring=grow(mm,5)&~mm&(a['src']==1)
   level=dtm[ring] if ring.sum()>=8 else dtm[mm]
   basez=float(np.percentile(level,17))-.1
   if not 2.45<height-basez<150:continue
   p,extras=refine(p,points,height,basez)
   p=p.intersection(sh.box(0,0,W*.5,H*.5))
   if p.geom_type!='Polygon' or p.is_empty:continue
   mm=raster(p,r.shape)
   key='B%03d'%(len(obs)+1)
   bnd=mm[[0,-1]].any() or mm[:,[0,-1]].any()
   status='candidate' if (not tall and (support<.48 or flat<.44 or (p.area<30 and occ<.56))) else ('review' if (bnd or inside>.1 or ring.sum()<8 or occ<.56) else 'main')
   obs.append(dict(id=key,cls='building',center=list(p.centroid.coords[0]),polygon=sh.to_geojson(p),extras=extras,bottom=basez,top=float(height),area=p.area,score=support,flat=flat,n=int(hi.sum()),status=status,clipped=bool(bnd),review='partial footprint or support' if status!='main' else '',under_ground_fraction=inside))
   built|=mm;seen=sh.union(seen,p)
 return obs,built
def cropzones(yx,limit=11.65):
 pts=yx[:,::-1]*.5
 if len(pts)<10:return
 if np.linalg.norm(np.ptp(pts,axis=0))<=limit:
  yield yx;return
 V=np.linalg.eigh(np.cov(pts.T))[1][:,-1];t=(pts-pts.mean(0))@V
 sel=t<np.median(t)
 if not sel.any() or sel.all():return
 yield from cropzones(yx[sel]);yield from cropzones(yx[~sel])
def trees(s,d,a,m,built):
 r=a['r'];z=a['z'];dtm=a['dtm'];rgb=d['rgb'].astype(float);g=(rgb[:,:,1]>rgb[:,:,0]*1.02)&(rgb[:,:,1]>rgb[:,:,2]*1.12)
 wood=m[:,:,2];selfmask=(r>1.22)&(r<24)&~grow(built,2)&(a['w']==0)&(a['src']!=3)
 raw=selfmask&((wood>.28)|(g&(wood>.12)&(r>2)))
 dense=ndi.uniform_filter(raw.astype('f'),4)
 mask=ndi.binary_opening(close(raw&(dense>.18),3),disk(1))&~grow(built,1)&(a['w']==0)
 mask=keep(mask,14)
 height=ndi.gaussian_filter(ndi.maximum_filter(np.where(raw,r,0),3),1.65)
 f=(.55*height+.82*ndi.distance_transform_edt(mask)*.5)*mask
 L=split(SimpleNamespace(s=.5,shape=mask.shape),f,mask,3.65)
 obs=[]
 for j,sl in enumerate(ndi.find_objects(L),1):
  if sl is None:continue
  for yx in cropzones(np.argwhere(L==j)):
   ij=tuple(yx.T);yx0=yx[raw[ij]]
   if len(yx0)<9:continue
   uv=tuple(yx0.T);xy=(yx[:,::-1]+.5)*.5;ctr=xy.mean(0);h=float(np.percentile(z[uv],90))
   q=np.floor(ctr*2).astype(int)[::-1];ground=dtm[tuple(q)]
   if not 1.5<h-ground<23 or a['w'][tuple(q)]>0:continue
   rv=xy-ctr;dirs=np.arange(12)*np.pi/6
   rad=np.quantile(rv@np.stack([np.cos(dirs),np.sin(dirs)]),.95,0)+.34
   rad=np.clip(ndi.gaussian_filter1d(rad,.75,mode='wrap'),.64,min(5.96,1.05*(h-ground)))
   lower=max(ground+.25,min(h-.85,np.percentile(z[uv],10)-.52,h-.43*(h-ground)))
   if (h-ground)<2.55:lower=ground+.12
   score=float(wood[uv].mean());pending=(a['src'][tuple(q)] in [0,4])
   obs.append(dict(id='T%03d'%(len(obs)+1),cls='tree',center=ctr,bottom=ground,top=h,lower=lower,radii=rad,n=len(yx0),score=score,parent_patch=j,status='candidate' if score<.23 else 'review' if pending else 'main',review='support or extent to verify' if pending else ''))
 return obs
def run(s):
 out=folder(s);d,a,m=data(s);b,mask=buildings(s,d,a,m);t=trees(s,d,a,m,mask)
 save(out/'buildings.json',b);save(out/'trees.json',t)
 np.save(out/'built.npy',mask)
 im=d['rgb'].copy()
 for q in b:
  p=sh.from_geojson(q['polygon']);cv2.polylines(im,[np.rint(np.array(p.exterior.coords)*2).astype('i')],True,(247,69,61) if q['status']!='candidate' else (255,137,42),1)
 for q in t:cv2.circle(im,tuple(np.int32(q['center']*2)),round(np.mean(q['radii'])*2),(62,255,100),1)
 img(out/'entities.png',im)
 print(s,len(b),Counter(q['status'] for q in b),len(t),Counter(q['status'] for q in t))
if __name__=='__main__':
 for s in sys.argv[1:] or sites:run(s)
