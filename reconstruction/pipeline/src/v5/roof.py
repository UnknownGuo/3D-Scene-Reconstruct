"""Refine tall slabs in the dominant facade frame with measured roof and facade distributions."""
from core import *
from shapely import affinity
def frame_at(p):
 xy=np.array(p.minimum_rotated_rectangle.exterior.coords)
 d=np.diff(xy,axis=0);u=d[np.argmax(np.linalg.norm(d,axis=1))]
 u=u/np.linalg.norm(u)
 return np.array([u,[-u[1],u[0]]]).T
def refine(poly,xyz,top,bottom):
 if top-bottom<13 or len(poly.interiors) or poly.area<150:return poly,[]
 pts=xyz[(xyz[:,2]>bottom+.48*(top-bottom))&(xyz[:,2]<top+7)]
 pts=pts[sh.contains_xy(poly,pts[:,0],pts[:,1])]
 if len(pts)<300:return poly,[]
 ctr=np.array(poly.centroid.coords[0]);B=frame_at(poly)
 X=(pts[:,:2]-ctr)@B
 # Robust bounds in narrow longitudinal strips recover real recesses. No invented balconies.
 left,low=np.percentile(X,.6,axis=0);right,high=np.percentile(X,99.4,axis=0)
 if right-left<12 or high-low<6:return poly,[]
 xs=np.linspace(left-.18,right+.18,max(5,round((right-left)/2.1)+1))
 values=[]
 for i in range(len(xs)-1):
  z=X[(X[:,0]>=xs[i]-.55)&(X[:,0]<xs[i+1]+.55),1]
  a,b=np.percentile(z,[1,99]) if len(z)>14 else (low,high)
  if b-a<(high-low)*.35:a,b=low,high
  values.append([a-.18,b+.18])
 vals=ndi.median_filter(np.array(values),size=(3,1),mode='nearest')
 # Consolidate adjacent measurements into straight runs.
 for col in vals.T:
  j=0
  while j<len(col):
   k=j+1
   while k<len(col) and np.ptp(col[j:k+1])<1.3:k+=1
   col[j:k]=np.median(col[j:k]);j=k
 def world(x0,y0,x1,y1):
  return sh.Polygon(np.asarray([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])@B.T+ctr)
 blocks=sh.union_all([sh.box(xs[i],lo,xs[i+1],hi) for i,(lo,hi) in enumerate(vals)]).simplify(.01)
 if blocks.geom_type!='Polygon':return poly,[]
 shell=sh.Polygon(np.array(blocks.exterior.coords)@B.T+ctr).intersection(poly.buffer(.01))
 if shell.geom_type!='Polygon' or shell.area<poly.area*.60 or not shell.is_valid:shell=poly
 shell=sh.set_precision(shell,.01).simplify(.14)
 if shell.geom_type!='Polygon' or not shell.is_valid:return poly,[]
 roof=pts[:,2]>top+.78
 extras=[]
 if roof.sum()>60:
  highpts=X[roof];ij=np.floor((highpts-[left,low])/.8).astype(int)
  offset=ij.min(0)-1;ij-=offset
  grid=np.zeros(np.max(ij,axis=0)+3,'i')
  np.add.at(grid,tuple(ij.T),1)
  labels,n=ndi.label(ndi.binary_closing(grid>=3))
  for j in range(1,n+1):
   hit=labels[tuple(ij.T)]==j
   if hit.sum()<55:continue
   z=np.percentile(pts[roof,2][hit],75)
   bounds=np.percentile(highpts[hit],[2,98],axis=0)
   if np.min(bounds[1]-bounds[0])<.95 or z>top+5:continue
   cap=world(*bounds.ravel()).intersection(shell.buffer(-.12))
   if cap.geom_type=='Polygon' and 3<cap.area<.38*shell.area and not any(cap.intersects(sh.from_geojson(t[0])) for t in extras):
    extras.append([sh.to_geojson(cap),float(z)])
 return shell,extras
