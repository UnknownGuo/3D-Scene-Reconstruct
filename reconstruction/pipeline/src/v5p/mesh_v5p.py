"""Build editable solids. Vertices local to each object's origin, preserve world transform."""
from objects import *
from ridge import prism
import shapely as sh
def level_mesh(poly,height):
    parts=sh.get_parts(sh.constrained_delaunay_triangles(poly))
    pts=sh.get_coordinates(parts).reshape(-1,4,2)[:,:3]
    vertices,ids=np.unique(pts.reshape(-1,2),axis=0,return_inverse=True)
    result=trimesh.creation.extrude_triangulation(vertices,ids.reshape(-1,3),height)
    assert abs(result.volume-poly.area*height)<.0001
    return result
def crown(q):
 R=np.array(q['radii']);n=len(R);lo=q['lower']-q['bottom'];hi=q['top']-q['bottom'];verts=[];faces=[];groups=[]
 def rings(name,profiles):
  first=len(verts)
  for k,(scale,z) in enumerate(profiles):
   for j in range(n):
    t=2*np.pi*j/n
    h=z if name!='树冠' else z+.045*(hi-lo)*np.sin(3*t+k*.8)*scale
    r=scale*R[j] if name=='树冠' else scale
    verts.append([r*np.cos(t),r*np.sin(t),h])
  for k in range(len(profiles)-1):
   for j in range(n):
    a=first+k*n+j;b=first+k*n+(j+1)%n;faces.extend([[a,b,b+n],[a,b+n,a+n]])
  for j in range(1,n-1):
   f=first+(len(profiles)-1)*n
   faces.extend([[first,first+j+1,first+j],[f,f+j,f+j+1]])
  groups.append([name,first,len(verts)])
 if lo>.2:
  radius=np.clip(hi*.024,.065,.23)
  rings('主干',[(radius*1.7,-.07),(radius,.22),(radius*.7,lo+.18)])
 rings('树冠',[(r,lo+(hi-lo)*u) for r,u in [(.35,0),(.79,.16),(1,.45),(.88,.72),(.6,.91),(.18,1)]])
 return np.asarray(verts),np.asarray(faces),groups
def mesh(s):
 out=base(s)/'v5-01p';objects=[];a=np.load(out/'land.npz');shape=a['src'].shape
 ev=out/'evidence.npz';old=np.load(work(s)/'legacy_masks/votes.npz');v=np.load(ev) if ev.exists() else old
 refs=v['refs'] if ev.exists() else v['ref'];names=v['names'];o,_=properties(rect(s))
 p=old['xyz'];g=grid(p[:,:2],o);flat=g[:,1]*shape[1]+g[:,0];keys=np.argsort(flat);sorted_idx=flat[keys]
 distmap=np.load(out/'depth.npz');depth0=distmap['z'];order=distmap['names']
 meshes={};lib=P/'assets/vehicles';opts=load(lib/'library.json')['choices']
 for typ in ['buildings','trees','vehicles']:
  for q in load(out/(typ+'.json')):
   key=q['id'];k=q['cls'];cen=np.array(q['center'])
   if k=='building':
    poly=sh.from_geojson(q['polygon'])
    model=prism(poly,q['bottom'],q['ridge']) if q.get('ridge') else level_mesh(poly,q['top']-q['bottom'])
    if q['extras']:
     top=[]
     for ring,z0 in q['extras']:
      cap=level_mesh(sh.from_geojson(ring),z0-q['top']);cap.apply_translation([0,0,q['top']-q['bottom']]);top.append(cap)
     model=trimesh.util.concatenate([model,*top])
    verts=np.asarray(model.vertices).copy();verts[:,:2]-=cen;faces=np.asarray(model.faces)
    assert model.volume>0 and model.is_watertight and model.is_winding_consistent and model.area_faces.min()>1.e-8
    area=raster(poly,shape)
   elif k=='tree':
    verts,faces,q['vertex_groups']=crown(q)
    phi=np.arange(12)*np.pi/6;poly=sh.Polygon(cen+np.stack([np.cos(phi),np.sin(phi)],1)*np.array(q['radii'])[:,None])
    area=raster(poly,shape)
   else:
    k0=q['template'];model=lib/(k0+'.npz');check(sha(model)==opts[k0]['sha256'],'changed vehicle')
    q['asset']=opts[k0]['sha256'];q['mesh']=k0
    objects.append(q);continue
   idx=np.flatnonzero(area);before=np.searchsorted(sorted_idx,idx);after=np.searchsorted(sorted_idx,idx,side='right')
   ii=np.concatenate([keys[b:e] for b,e in zip(before,after)])
   f=refs[ii,0 if k=='building' else 2].ravel();ids,cnt=np.unique(f[f>0],return_counts=True)
   q['mask_frames']=names[ids[np.argsort(-cnt)[:8]]-1]
   zt=depth0[:,area];hits=np.sum((zt>q['bottom']+1)&(zt<q['top']+2),axis=1)
   q['frames']=order[np.argsort(-hits)[:10][hits[np.argsort(-hits)[:10]]>=3]]
   if len(q['frames'])<2 and len(q['mask_frames'])<2:q['status']='candidate';q['review']='insufficient witnesses'
   q['mesh']=key;meshes[key+'v']=np.float32(verts);meshes[key+'f']=np.int32(faces);objects.append(q)
 np.savez_compressed(out/'solids.npz',**meshes);save(out/'inventory.json',objects)
 print(s,Counter((q['cls'],q['status']) for q in objects))
if __name__=='__main__':
 for s in sys.argv[1:] or sites:mesh(s)
