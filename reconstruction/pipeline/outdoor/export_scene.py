"""Assemble a standalone file from arrays and native workspaces, without executable handlers."""
import sys,hashlib,json
import numpy as np
from pathlib import Path
OUTDOOR=Path(__file__).resolve().parent

def validate_surface(a):
    """Reject malformed land.npz before any cells can be skipped by the layer loop."""
    shape = a["h"].shape
    if len(shape) != 2:
        raise ValueError(f"land.npz h shape {shape} must be two-dimensional")
    for name in ("src", "w", "level", "cls"):
        if a[name].shape != shape:
            raise ValueError(f"land.npz {name} shape {a[name].shape} differs from h {shape}")
    for name, codes in (("src", (0, 1, 2, 3, 4)), ("w", (0, 2, 4))):
        invalid = ~np.isin(a[name], codes)
        if invalid.any():
            raise ValueError(f"land.npz {name} unsupported code in {invalid.sum()} cells")
    land = a["src"] > 0
    water = a["w"] > 0
    overlap = np.count_nonzero(land & water)
    if overlap:
        raise ValueError(f"land.npz land/water overlap in {overlap} cells")
    for name, active in (("h", land), ("level", water)):
        invalid = np.count_nonzero(active & ~np.isfinite(a[name]))
        if invalid:
            raise ValueError(f"land.npz {name} nonfinite in {invalid} active cells")

def shore_tiles(a, z):
    """Close each shared land/water edge once. Leave empty cells and the perimeter open."""
    src, wet, level = a["src"], a["w"], a["level"]
    h, w = src.shape
    index = 0
    # Neighbor offset and first endpoint, traversed counterclockwise around land.
    for dx, dy, ox, oy in ((1, 0, 1, 0), (0, 1, 1, 1), (-1, 0, 0, 1), (0, -1, 0, 0)):
        y0, y1 = max(0, -dy), min(h, h - dy)
        x0, x1 = max(0, -dx), min(w, w - dx)
        j, i = np.nonzero((src[y0:y1, x0:x1] > 0) &
                          (wet[y0+dy:y1+dy, x0+dx:x1+dx] > 0))
        # At most two triangles per edge; respect the existing 16,000-face object limit.
        for start in range(0, len(i), 8000):
            y = j[start:start+8000] + y0
            x = i[start:start+8000] + x0
            temporary = (src[y, x] == 4) | (wet[y+dy, x+dx] == 4)
            for layer, status, mask in ((4, "inferred", ~temporary), (7, "placeholder", temporary)):
                if not mask.any():
                    continue
                u, v = x[mask] + ox, y[mask] + oy
                # Use the actual Blender float32 endpoint heights before testing equality.
                p = np.c_[u * .5, v * .5, z[v, u].astype("f")]
                q = np.c_[(u-dy) * .5, (v+dx) * .5, z[v+dx, u-dy].astype("f")]
                r, t = p.copy(), q.copy()
                r[:, 2] = t[:, 2] = level[y[mask]+dy, x[mask]+dx].astype("f")
                d0, d1 = p[:, 2] - r[:, 2], q[:, 2] - t[:, 2]
                left = np.stack([q, p, r], axis=1)
                right = np.stack([q, r, t], axis=1)
                # If the bank crosses the water plane, split at the crossing, not a diagonal.
                cross = d0 * d1 < 0
                if cross.any():
                    factor = d0[cross] / (d0[cross] - d1[cross])
                    cut = r[cross] + factor[:, None] * (t[cross] - r[cross])
                    left[cross, 0] = right[cross, 1] = cut
                faces = np.concatenate([left[d0 != 0], right[d1 != 0]]).astype("f")
                if len(faces):
                    # Apply the existing reopen check to Blender's actual vertex precision.
                    v = faces.astype("d")
                    normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
                    if not np.isfinite(v).all() or (np.linalg.norm(normals, axis=1) < 1e-9).any():
                        raise ValueError(f"degenerate shore geometry in tile {index}")
                    yield f"shore_{index:06d}", layer, status, faces
                    index += 1

def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def pack(s,batch):
 sys.path.insert(0,str(OUTDOOR.parent/'src/v5p'))
 from style import bpy,P,C,G,mat,evidence,write
 from triangulate import stable_faces
 from mathutils import Matrix
 out=OUTDOOR/'jobs'/s/batch/'assembly';lib=P/'assets/vehicles'
 with np.load(out/'land.npz') as surface:a=dict(surface)
 validate_surface(a)
 bpy.ops.wm.open_mainfile(filepath=str(P/'releases/v5-01/viewport.blend'),load_ui=True)
 for ob in list(C.scene.objects):bpy.data.objects.remove(ob,do_unlink=True)
 palette=mat();x,X,y,Y=read(out/'domain.json')['extent']
 root=out.parent;meta=read(root/'alignment.json');geo=meta['projection']
 scene=C.scene;scene.name=s+' · Outdoor';scene['site']=s;scene['status']='DEVELOPMENT ONLY • 未验收'
 scene['local_to_flight_translation_m']=[float(x),float(y),0.];scene['flight_to_local_translation_m']=[float(-x),float(-y),0.]
 scene['axis']='X east | Y north | Z up | m';scene['vertical']=geo['source']+' '+geo['alt']+'; no external vertical check'
 scene['local_rect_m']=[float(t) for t in [x,X,y,Y]]
 scene['geographic_origin']=geo['latlon'];scene['projection_json']=json.dumps(geo)
 scene['sfm_to_flight_sim3']=json.dumps(meta['transform'])
 scene['source_digest']=meta['source']
 files=['inventory.json','land.npz','solids.npz','domain.json','water.json','vehicle_audit.json','evidence.json','camera.json','facades.json','materials.json','materials.npz','coarse.json']
 scene['evidence_path']=str(out.relative_to(P))+'/';scene['evidence_sha256']=json.dumps({n:digest(out/n) for n in files if (out/n).exists()})
 framing=read(out/'camera.json')['chosen'];scene['overview_degrees']=[float(framing[n]) for n in ['bearing','elevation']]
 scene['variant']='Outdoor / '+batch
 scene['mode_notes']='浏览显示已确认存在的对象。编辑默认隐藏待核和补面。证据显示全部候选。'
 def mesh(name,v,f,code):
  me=bpy.data.meshes.new(name);me.from_pydata(v.tolist(),[],f.tolist());me.update()
  if isinstance(code,int):me.materials.append(palette[code])
  else:
   for m in palette:me.materials.append(m)
   me.polygons.foreach_set('material_index',np.ascontiguousarray(code,dtype='i'))
  return me
 def put(key,k,geom,kind,src,cen):
  ob=bpy.data.objects.new(key,geom);bpy.data.collections[G[k]].objects.link(ob);ob.location=cen
  ob['uid']=key;ob['source']=src;ob['cls']=kind;ob.color=evidence(k)
  return ob
 H,W=a['h'].shape
 # Shared corner estimate gives all adjacent patches the same boundary.
 # Measured and screened inferred heights take precedence over placeholders.
 def corners(sel):
  hs=np.where(sel,a['h'],0)
  def pool(v):
   b=np.pad(v,1);return b[:-1,:-1]+b[:-1,1:]+b[1:,:-1]+b[1:,1:]
  return pool(hs),pool(sel.astype(float))
 num,den=corners(np.isin(a['src'],[1,2,3]));n0,d0=corners(a['src']>0)
 z=np.where(den>0,num/np.maximum(1,den),n0/np.maximum(1,d0))
 for k,kind,code,src in [(3,'terrain',1,'observed'),(4,'terrain',2,'inferred'),(5,'vegetation',3,'visible_veg'),(7,'terrain',4,'placeholder'),(6,'water',2,'inferred'),(8,'water',4,'placeholder')]:
  wet=kind=='water';sel=a['w']==code if wet else a['src']==code
  for ix,level in enumerate(np.unique(a['level'][sel]) if wet else [None]):
   for yi in range(0,H,125):
    for xi in range(0,W,125):
     view=np.s_[yi:yi+125,xi:xi+125];m=sel[view]
     if wet:m=m&(a['level'][view]==level)
     j,i=np.where(m)
     if not len(i):continue
     j+=yi;i+=xi;t=j*(W+1)+i
     v,ids=np.unique(np.stack([t,t+1,t+W+2,t+W+1],1),return_inverse=True)
     ids=ids.reshape(-1,4);zz=np.full(len(v),level) if wet else z.ravel()[v];xyz=np.c_[v%(W+1)*.5,v//(W+1)*.5,zz]
     key=f'{G[k][:2]}_{ix:02}_{yi:03}_{xi:03}';me=mesh(key,xyz,ids,6 if wet else a['cls'][j,i])
     ob=put(key,k,me,kind,src,(0,0,0));ob['evidence']='land.npz';ob['tile_xy']=[int(xi),int(yi)]
 shore_count=0
 for key,k,src,faces in shore_tiles(a,z):
  vertices,ids=np.unique(faces.reshape(-1,3),axis=0,return_inverse=True)
  # Unmeasured sidewalls use the existing unknown material, never a measured class.
  ob=put(key,k,mesh(key,vertices,ids.reshape(-1,3),0),'shore',src,(0,0,0))
  ob['evidence']='land.npz';ob['role']='water_land_seam'
  shore_count+=len(faces)
 scene['shore_faces']=shore_count
 solids=np.load(out/'solids.npz');cache={}
 for q in read(out/'inventory.json'):
  kind=q['cls'];key=q['id'];code={'building':1,'tree':3,'vehicle':7}[kind];k={'building':0,'tree':2,'vehicle':1}[kind]
  if q['status']=='review':k=9
  if q['status']=='candidate':k=10
  mid=q['mesh']
  if mid not in cache:
   if kind=='vehicle':
    asset=lib/(mid+'.npz');assert digest(asset)==q['asset']
    data=np.load(asset);v=data['v'];f,changes=stable_faces(v,data['f']);scene['retessellated_'+mid]=json.dumps(changes)
   else:v=solids[mid+'v'];f=solids[mid+'f']
   cache[mid]=mesh(mid,v,f,code)
  ob=put(key,k,cache[mid],kind,q['status'],[*q['center'],q['bottom']])
  if 'R' in q:ob.rotation_mode='QUATERNION';ob.rotation_quaternion=Matrix(q['R']).to_quaternion()
  if 'template_scale' in q:ob.scale=q['template_scale']
  for part,start,end in q.get('vertex_groups',[]):ob.vertex_groups.new(name=part).add(list(range(start,end)),1.,'REPLACE')
  ob['evidence']='inventory.json#'+key;ob['exists_confirmed']=q['status']!='candidate';ob['reason']=str(q.get('review',''))
  for field in ['center','frames','mask_frames','template','score','top','bottom','residual','wheel_source','parent_patch','clipped','asset','roof_form','facade_bands','existence_rule','template_scale','origin_hypothesis','near_views']:
   if field in q:ob[field]=json.dumps(q[field],ensure_ascii=False) if isinstance(q[field],list) else q[field]
  if kind=='tree':
   ob['max_diameter_m']=2*max(q['radii'])
   ob.pass_index=int(q['parent_patch'])
   ob['树群编号']=int(q['parent_patch'])
  if kind=='vehicle':ob['yaw_axis_deg']=q['yaw'];ob['heading']='front/back ambiguous'
 C.view_layer.update()
 write(out/'Scene.blend')
 print(s,'saved',len(scene.objects),flush=True)
if __name__=='__main__':pack(*sys.argv[sys.argv.index('--')+1:])
