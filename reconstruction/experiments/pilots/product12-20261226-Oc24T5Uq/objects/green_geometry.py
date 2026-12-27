from support import *
from scipy import ndimage as nd
from build_library import csg,extract,combined,hull
def split_tree(x,z):
 v=original(x,z,'v');f=original(x,z,'f');parts=connected(v,f)
 n=x['props'].get('stem_count')
 if n is not None:
  shapes=[(len(u),len(g)) for u,g in parts]
  starts=[j for j in range(len(shapes)-2) if shapes[j:j+3]==[(34,64),(14,24),(14,24)]]
  assert len(starts)==n
  trunk=[parts[j] for j in starts]
  skip=set(k for j in starts for k in range(j,j+3))
  # Thin short connectors, if present, are not canopy material.
  crown=[b for j,b in enumerate(parts) if j not in skip and (not (j>starts[-1] and shapes[j]==(12,20)))]
  assert crown
 else:
  trunk=[b for b in parts if len(b[0])==36]
  crown=[b for b in parts if len(b[0])!=36]
  assert len(crown)==1
 return [(u,pos(u,g)) for u,g in crown],trunk

def acceptable(v,f):
 return not verify(v,f,False)['cgal'] and not verify(v.astype('f'),f,False)['cgal']
def sampled_envelope(v,f):
 """Repair folded source crowns by filling the local sampled shell, not its global convex hull."""
 from skimage.measure import marching_cubes
 T=v[f];lo=v.min(0);size=np.ptp(v,0)
 pitch=np.clip(max(size)/48,.16,.75)
 shape=(np.ceil(size/pitch).astype(int)+9)
 grid=np.zeros(shape,bool)
 n=np.ceil(np.max(np.sqrt(sq(T-np.roll(T,1,axis=1))),axis=1)*1.5/pitch).astype(int)
 n=np.clip(np.ceil(np.log2(np.maximum(1,n))).astype(int),0,6)
 for power in np.unique(n):
  m=2**power;a,b=np.triu_indices(m+1);w=np.stack((a,b-a,m-b),1)/m
  u=T[n==power]
  for i in range(0,len(u),64):
   pts=(w@u[i:i+64]).reshape(-1,3)
   ix=np.rint((pts-lo)/pitch).astype(int)+4
   grid[tuple(ix.T)]=True
 # Close gaps from inconsistent triangle orientation; preserve separate crown patches.
 mask=nd.binary_dilation(grid,np.ones((3,3,3),bool),iterations=2)
 mask=nd.binary_fill_holes(mask)
 mask=nd.binary_erosion(mask,np.ones((3,3,3),bool))
 field=nd.gaussian_filter(mask.astype('f'),.85)
 x,g,_,_=marching_cubes(field,.39,allow_degenerate=False)
 u=dv(x);u=(u-u.min(0))/np.ptp(u,0)*size+lo
 g=pos(u,iv(g))
 try:
  a,b=extract(csg(u,g).simplify(.19*pitch))
  if acceptable(a,b):return a,b,'reconstructed_local_envelope'
 except Exception:pass
 if acceptable(u,g):return u,g,'reconstructed_local_envelope_dense'
 a,b=hull(v)
 return a,b,'convex_last_resort'
def closed_crown(src):
 v,f=stack(src)
 if acceptable(v,f):return v,f,'source_closed'
 if len(src)>1:
  try:
   if all(acceptable(a,b) for a,b in src):
    a,b=extract(combined([csg(a,b) for a,b in src]).simplify(.002))
    if acceptable(a,b):return a,b,'overlap_union'
  except Exception:pass
 return sampled_envelope(v,f)
def seat(v,f,H):
 cov=H.under(v)
 if not len(cov):raise ValueError('crown outside support')
 old=gap(v[f],cov)
 if old>1000:raise ValueError('no overlap')
 target=np.clip(old,2.12,2.86)
 # Preserve the high silhouette when lower clearance needs adaptation.
 h=np.ptp(v[:,2]);zmax=v[:,2].max()
 rate=float(np.clip(1-(target-old)/max(h,.10),.60,2.8))
 out=v.copy();out[:,2]=zmax+rate*(v[:,2]-zmax)
 adjust=target-gap(out[f],cov)
 if old>target and abs(adjust)>.05:
  # Monotone one-dimensional solve while holding the crown top fixed.
  lo=1.;hi=3.2
  for _ in range(6):
   rate=.5*(lo+hi);out[:,2]=zmax+rate*(v[:,2]-zmax)
   if gap(out[f],cov)>target:lo=rate
   else:hi=rate
  adjust=target-gap(out[f],cov)
 out[:,2]+=adjust
 return out,dict(original_clearance=old,clearance_m=gap(out[f],cov),top_delta_m=adjust,height_scale=rate,
                 source_outside_vertices=int(np.sum(~np.isfinite(H(v[:,:2])))))
def root_offset(t):
 v,f=t;lo=v[:,2].min()
 lower=v[v[:,2]<lo+.4]
 if len(lower)<4:lower=v[np.argsort(v[:,2])[:min(9,len(v))]]
 ctr=np.median(lower[:,:2],axis=0)
 rad=np.percentile(np.sqrt(sq(lower[:,:2]-ctr)),55)
 return ctr,float(np.clip(rad,.065,.25))
def soffit(tri,center,r):
 v,f=prism(circle(center,r,10),-1.,0.)
 top=v[f];top=top[(top[:,:,2]==0).all(1)]
 return gap(tri,top)
def make_stem(tri,orig,rad,H,obstacles,previous):
 candidates=[];xy0=orig.copy()
 # Test the actual shaft area against the projected lower side of the crown.
 for step in [0,.25,.55,1.,1.7,2.5,4.,7.]:
  if step:
   phi=np.arange(12)*np.pi/6
   pts=xy0+np.c_[np.cos(phi),np.sin(phi)]*step
  else:pts=np.array([xy0])
  for xy in pts:
   z=float(H(xy))
   if not np.isfinite(z):continue
   if any(np.linalg.norm(xy-c)<rad+r+.015 for c,r in previous):continue
   end=soffit(tri,xy,rad)
   if not .3<end-z<80:continue
   base=H(circle(xy,rad,10).exterior.coords)
   if not np.all(np.isfinite(base)):continue
   foot=float(min(base.min(),z))-.012
   v,f=prism(circle(xy,rad,10),foot,end-.0015)
   bad=obstacles.overlaps(v[f])
   rec=dict(source_xy=orig,xy=xy,offset_m=np.linalg.norm(xy-orig),radius_m=rad,terrain_interface=float(z),
    end_z=end-.0015,base_z=foot,other_hits=bad,method='terrain_to_crown_prism')
   if not bad:return v,f,rec
   candidates.append((v,f,rec))
 # Displaced stem-to-crown source sections can miss even the last search ring.
 # Use a point inside the crown plan, closest to the original support.
 for i in np.argsort(sq(tri[:,:,:2].mean(1)-orig))[:80]:
  xy=tri[i,:,:2].mean(0);z=float(H(xy))
  if not np.isfinite(z):continue
  if any(np.linalg.norm(xy-c)<rad+r+.015 for c,r in previous):continue
  end=soffit(tri,xy,rad)
  if not .3<end-z<80:continue
  v,f=prism(circle(xy,rad,10),z-.02,end-.0015)
  bad=obstacles.overlaps(v[f])
  rec=dict(source_xy=orig,xy=xy,offset_m=np.linalg.norm(xy-orig),radius_m=rad,terrain_interface=float(z),
    end_z=end-.0015,base_z=z-.02,other_hits=bad,method='interior_crown_prism')
  if not bad:return v,f,rec
  candidates.append((v,f,rec))
 if candidates:return candidates[0]
 raise ValueError('No safe ground connection at source crown')
def make_shrub(v,H):
 # Full lower ring follows the terrain, retaining a closed solid down to the ground.
 xy=sh.convex_hull(sh.multipoints(v[:,:2])).simplify(.04)
 r=np.asarray(sh.orient_polygons(xy).exterior.coords)[:-1]
 z=H(r);zc=H(r.mean(0))
 bottom=np.minimum(z,zc)
 if not np.isfinite(zc):raise ValueError('off ground shrub')
 bottom=np.where(np.isfinite(bottom),bottom,zc)
 top=max(v[:,2].max(),float(np.nanmax(z))+.45)
 h=max(.5,min(2.1,top-zc))
 p=r.mean(0)
 n=len(r);x=np.arange(n);y=np.roll(x,-1)
 w=[np.c_[r*.84+.16*p,bottom-.025],np.c_[r,np.full(n,zc+.38*h)],np.c_[r*.69+.31*p,np.full(n,zc+.85*h)]]
 a=np.vstack([*w,[[*p,bottom.min()-.025],[*p,zc+h]]])
 f=np.vstack([np.c_[x,y,y+n],np.c_[x,y+n,x+n]])
 b=np.vstack([f,f+n,np.c_[y,x,np.full(n,3*n)],np.c_[x+2*n,y+2*n,np.full(n,3*n+1)]])
 return a,b,dict(method='closed_terrain_skirt_shrub',base_m=bottom.min()-.025,top_m=zc+h,source_height=float(np.ptp(v[:,2])))
