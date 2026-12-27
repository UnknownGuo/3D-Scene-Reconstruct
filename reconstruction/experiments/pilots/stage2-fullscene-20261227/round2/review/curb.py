"""Developable twin light from co-registered spectrum + surface. No model-side overrides."""
from ortho import *
from scipy.optimize import linprog
from curate import cgal
from collections import Counter

def XY(P):return np.column_stack((P,np.ones(len(P))))
def design(u):
 a=nd.binary_closing(u['blue'],iterations=7);labels,n=nd.label(a);i=np.argmax(np.bincount(labels[u['prior']],minlength=n+1)[1:])+1
 hull=cv2.convexHull(np.argwhere(labels==i)[:,::-1].copy().astype('i4'));c=cv2.approxPolyDP(hull,.4/float(u['span']),True).reshape(-1,2);req(len(c)==4,'not a double triangular light');p=u['lo']+c*u['span'];diags=np.linalg.norm(p[:2]-p[2:],axis=1);p=np.roll(p,-np.argmin(diags),axis=0);req(sh.is_ccw(sh.LinearRing(p)),'orientation');return p

def solve(tri,roof,p):
 # Clip actual upper triangles against the two wings: extremal distance
 # between piecewise affine roofs must occur at one of the clipped vertices.
 keep=roof & (tri[:,:,:2].max(1)>=p.min(0)).all(1)&(tri[:,:,:2].min(1)<=p.max(0)).all(1)
 sel=tri[keep];A=np.stack([XY(x[:,:2]) for x in sel]);valid=np.linalg.det(A)>1.e-8;sel=sel[valid];Z=np.linalg.solve(A[valid],sel[:,:,2,None])[:,:,0];src=sh.polygons(sel[:,:,:2]);ads=[];heights=[];wings=[];bottom={}
 for ids in [[0,1,2],[2,3,0]]:
  q=p[ids];ij=np.linalg.inv(XY(q))@np.eye(4)[ids];shape=sh.Polygon(q);wings.append((shape,ij));cells=sh.intersection(src,shape);req(abs(sum(sh.area(cells))-shape.area)<1.e-5,'parent not a TIN')
  pts,ix=sh.get_coordinates(cells,return_index=True);M=XY(pts);ads.append(M@ij);heights.append((M*Z[ix]).sum(1))
  for i,j in zip(ids,ids[1:]):
   line=sh.LineString([p[i],p[j]]);pts,ix=sh.get_coordinates(sh.intersection(src,line),return_index=True);a=p[i];b=p[j]-a;t=(pts-a)@b/np.dot(b,b);order=np.argsort(t);order=order[np.r_[True,np.diff(t[order])>1.e-5]];req(t[order[0]]<1.e-5 and t[order[-1]]>.99999,'incomplete return');bottom[i]=np.c_[pts,(XY(pts)*Z[ix]).sum(1)][order];bottom[i][0,:2]=p[i];bottom[i][-1,:2]=p[j]
 H=np.vstack(ads);z=np.concatenate(heights);fit=linprog(np.ones(4),A_ub=-H,b_ub=-z-.025,bounds=(None,None),method='highs');req(fit.success,'no seated light');h=fit.x;gap=H@h-z;req(gap.min()>.024 and gap.max()<.75,'unconvincing raised glazing '+str(gap.max()));return wings,bottom,h,gap

class Surface:
 def __init__(self):self.v=[];self.f=[];self.by={}
 def tri(self,points):
  ids=[]
  for x in points:
   t=tuple(np.asarray(x,'f4'))
   if t not in self.by:self.by[t]=len(self.v);self.v.append(t)
   ids.append(self.by[t])
  req(len(set(ids))==3,'float collapse');self.f.append(ids)
 def arrays(self):return np.array(self.v,'f4'),np.array(self.f,'i4')

def cover(wings,bottom,p,h):
 body=Surface();frame=Surface();hits=[];axis=(p[2]-p[0])/np.linalg.norm(p[2]-p[0]);T=np.array([axis,[-axis[1],axis[0]]]).T
 for shape,ij in wings:
  q=sh.get_coordinates(shape)[:3];ctr=q.mean(0);centre=np.r_[ctr,XY([ctr])@ij@h]
  for i in [int(np.argmin(np.linalg.norm(p-x,axis=1))) for x in q[:2]]:
   foot=bottom[i].copy();foot[-1]=bottom[(i+1)%4][0];top=np.c_[foot[:,:2],XY(foot[:,:2])@ij@h];hits.extend(foot)
   for a,b,c,d in zip(top,top[1:],foot,foot[1:]):body.tri([centre,a,b]);body.tri([a,c,d]);body.tri([a,d,b])
  body.tri([centre,np.r_[q[2],XY([q[2]])@ij@h],np.r_[q[0],XY([q[0]])@ij@h]])
  # Closed polygons of the glazing beads, clipped in the two roof planes. Contact
  # lines are open boundaries, with no coincident coplanar underfaces.
  local=(q-p[0])@T;inset=sh.Polygon(local).buffer(-.012,join_style='mitre');wells=[];box=inset.buffer(-.095,join_style='mitre')
  for a in np.arange(-14,15)*1.34:
   for b in np.arange(-10,11)*1.65:
    cell=box.intersection(sh.box(a+.033,b+.033,a+1.34-.033,b+1.65-.033))
    if cell.area>.027:wells.append(cell)
  ring=inset.difference(sh.union_all(wells));
  def world(coords):
   xy=coords@T.T+p[0];return np.c_[xy,XY(xy)@ij@h]
  for t in sh.get_parts(sh.constrained_delaunay_triangles(ring)):
   u=sh.get_coordinates(sh.orient_polygons(t))[:3];frame.tri(world(u)+[0,0,.041])
  for line in sh.get_rings(sh.orient_polygons(ring)):
   pts=world(sh.get_coordinates(line));top=pts+[0,0,.041]
   for a,b,c,d in zip(top,top[1:],pts,pts[1:]):frame.tri([a,c,d]);frame.tri([a,d,b])
 return body,frame,np.array(hits)

def make(rec,cache,root):
 key=rec['id'];site=rec['site'];dest=root/site;dest.mkdir(parents=True,exist_ok=True);raw=cache/(key+'.npz');u=np.load(raw);tri,roof=base(rec);p=design(u);w,bt,h,g=solve(tri,roof,p);body,beads,hits=cover(w,bt,p,h);shape=sh.Polygon(p);iy,ix=np.indices(u['Z'].shape);yes=sh.contains_xy(shape,ix*u['span']+u['lo'][0],iy*u['span']+u['lo'][1]);ok=u['blue']|u['gold'];agreement=lambda label:float(np.mean(label[ok]==u['blue'][ok]));before=agreement(u['prior']);after=agreement(yes);pri=sh.union_all(sh.polygons(tri[rec['faces'],:,:2]));corn=len(sh.get_coordinates(pri))-1
 # A seat is checked against its supporting triangle, not mean altitude.
 import trimesh
 near=tri[roof&(tri[:,:,:2].max(1)>=p.min(0)).all(1)&(tri[:,:,:2].min(1)<=p.max(0)).all(1)];worst=0.
 for x in hits.astype('f4').astype(float):worst=max(worst,np.linalg.norm(trimesh.triangles.closest_point(near,np.broadcast_to(x,(len(near),3)))-x,axis=1).min())
 ev=dict(parent=key,raw=sha(raw),frames=[x['camera']for x in rec['views']],corners=len(p),original=corn,base_contacts=len(hits),max_contact_m=worst,seated=bool(worst<.001),surface_class='open_attached',footprint=p,elevations=h,standoff_m=np.percentile(g,[0,50,100]),min_votes=2,covered=int((ok&yes).sum()),prior_agreement=before,agreement=after,scope='common valid colour cells; internally fitted, not withheld; 4 cm grid. No exact sash count claim.',area_xy_m2=shape.area,rt='welded glass substrate remains the sole RF surface; display returns / frame omitted',code=sha(__file__))
 req(ev['seated'] and after>before,'no optical gain');extras=[];proof={}
 for part,mesh,material in [('skylight',body,'glass'),('mullion',beads,'metal')]:
  v,f=mesh.arrays();check=cgal(v,f);print(site,key,part,v.shape,len(f),check,'plane standoff',np.round(ev['standoff_m'],3),round(before,3),round(after,3),'seat',worst,flush=True);req(check.get('valid')and not check.get('intersect'),'invalid cover geometry');proof[part]=check;name='Light_'+key+'_'+part;np.savez_compressed(dest/(name+'.npz'),v=v,f=f);extras.append(dict(id=name,site=site,kind=part,material=material,parent=key,mesh=name+'.npz',topology='open_surface',evidence=dict(ev,method='joint support constrained twin planar fit' if part=='skylight'else 'inferred segmented roof beads; spacing prior'),rt_omit=True,inferred=True,source='inferred'))
 save(dest/(key+'.json'),dict(ev,intersect=any(x['intersect']for x in proof.values()),proof=proof));return extras
if __name__=='__main__':
 bank={};dest=Path(sys.argv[2]);req(not dest.exists(),'do not overwrite')
 for r in cases():bank.setdefault(r['site'],[]).extend(make(r,Path(sys.argv[1]),dest))
 for site,ex in bank.items():save(dest/site/'patch.json',dict(site=site,extras=ex))
