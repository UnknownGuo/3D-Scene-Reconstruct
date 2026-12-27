"""D5 fallback-only natural crown fitter. Blender 5.2.2; no save, reload, network or process exit."""
import collections,hashlib,json,math,runpy,ctypes as ct
from pathlib import Path
import bpy,numpy as np
from mathutils import Matrix,Vector
from mathutils.bvhtree import BVHTree
G=Path(__file__).resolve().parent
R=G.parents[1]/'round2'
BASE=runpy.run_path(str(R/'src/trees_fit.py'))
assert (BASE['MIN_CLEARANCE'],BASE['MAX_SCALE_RATIO'],BASE['MAX_STEM_INSET'])==(2.,2.65,.65)
load=lambda p: json.loads(p.read_text())
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
DOTS=np.array([(math.cos(a),math.sin(a),z) for a in np.arange(12)*math.pi/12 for z in (0.,-.5,.5,-1.,1.)],float).T
SHIFTS=np.array([(0,0),(-1,0),(1,0),(0,1),(0,-1),(-1,-1),(1,1),(-1,1),(1,-1)],float)

def read_mesh(mesh):
 v=np.empty(3*len(mesh.vertices),'f4');mesh.vertices.foreach_get('co',v)
 f=np.empty(len(mesh.loops),'i4');mesh.loops.foreach_get('vertex_index',f)
 assert len(mesh.polygons)*3==len(f)
 return v.reshape(-1,3),f.reshape(-1,3)

def world(o):
 t=np.array(BASE['object_matrix'](o));v,f=read_mesh(o.data)
 return v@t[:3,:3].T+t[:3,3],f

def bounds(v):return np.stack((v.min(0),v.max(0)))

def terrain_envelope(scene,folder,md):
 # The original upper grid remains mandatory. Also clip the current display triangles
 # into the same cells in case another assembly stage raised the ground.
 b=BASE['NewBounds'](folder/'upper.npz',md['entities']['Terrain']['source_hash'])
 v,f=world(scene.objects['Terrain']);v=np.ascontiguousarray(v,dtype='f8');f=np.ascontiguousarray(f,dtype='i4');origin=np.ascontiguousarray(b.origin,dtype='f8')
 assert np.isfinite(v).all() and 0<=f.min() and f.max()<len(v) and origin.shape==(2,)
 lo=np.full(b.heights.shape,np.inf);hi=-lo.copy();fn=ct.CDLL(str(R/'src/libupper.so')).ranges
 fn.restype=None;fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_int,ct.c_double,ct.c_void_p,ct.c_void_p]
 fn(v.ctypes.data,f.ctypes.data,len(f),origin.ctypes.data,*lo.shape,b.step,lo.ctypes.data,hi.ctypes.data)
 hi[~np.isfinite(hi)]=np.nan;b.heights=np.maximum(b.heights,hi)
 return b

def library(scene):
 d={};poses=[];existing={o['display_template']:o.data for o in scene.objects if o.get('kind')=='canopy' and o.get('display_template') and o.get('source_role')==0}
 for p in sorted((G/'ready').glob('*.crown.npz')):
  with np.load(p,allow_pickle=False) as z:v=z['v'];f=z['f'];color=z['color_index'];meta=json.loads(str(z['meta']))
  key=meta['id'];assert sha(p)==load(p.with_suffix('.json'))['sha256'] and meta['license']=='CC0-1.0' and meta['check']==dict(valid=True,closed=True,intersect=False)
  assert v[:,2].min()==0 and np.isfinite(v).all()
  if key in existing:
   vv,ff=read_mesh(existing[key]);assert np.array_equal(vv,v) and np.array_equal(ff,f)
  bvh=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
  d[key]=dict(v=v.astype(float),mean=v.astype(float).mean(0),f=f,palette=color,meta=meta,bvh=bvh,mesh=existing.get(key),support=bounds(v@DOTS))
  # Local principal-axis adaptation only (R @ diagonal, never shear). Keep original ratio gate across all three axes.
  for i in range(12):
   angle=i*math.pi/6;c=math.cos(angle);s=math.sin(angle);rotation=np.array([[c,-s],[s,c]])
   for stretch in ((1.,1.28,1/1.28,1.56,1/1.56) if i%3==0 else (1.,)):
    mat=rotation@np.diag([stretch,1.]);b=bounds(v[:,:2]@mat.T);size=b[1]-b[0]
    poses.append((key,mat,b.mean(0),[*size,float(v[:,2].max()),stretch]))
 assert 3<=len(d)<=5
 return d,poses,np.array([p[3] for p in poses])

def obstacles(scene):
 points=[];boxes=[];names=[];faces=[]
 for o in scene.objects:
  if o.type!='MESH' or o.name.startswith(('EV_','ED_')) or o.get('kind') in {'canopy','trunk','terrain','water_tone'}:continue
  if not len(o.data.vertices):continue
  v,f=world(o);assert np.isfinite(v).all();points.append(v);boxes.append(bounds(v));names.append(o.name);faces.append(f)
 return points,np.array(boxes).reshape(-1,2,3),names,faces,{}

def near(box,obs,pad=.006):
 return np.where(((obs[:,0]<box[1]+pad)&(obs[:,1]>box[0]-pad)).all(1))[0]

def physical_index(obs,j):
 points,boxes,names,faces,index=obs
 if j not in index:
  v=points[j];f=faces[j];t=v[f];index[j]=(BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True,epsilon=.0001),t.min(1),t.max(1))
 return index[j]

def exterior(center,mesh):
 # A clear segment to infinity witnesses exterior. Two nonaxial rays to avoid edge ambiguity.
 n=0
 for u in ((.011,.027,1.),(-.009,.013,1.),(.019,1.,-.028),(-1.,.022,.035),(1.,.031,-.045),(-.041,-1.,-.033)):
  if mesh.ray_cast(Vector(center),Vector(u))[0] is None:
   n+=1
   if n==2:return True
 return False

def free_box(b,obs,j):
 mesh,lo,hi=physical_index(obs,j);center=b.mean(0);p=mesh.find_nearest(Vector(center))
 return p[0] is not None and p[3]>np.linalg.norm(b[1]-center)+.007 and exterior(center,mesh)

def triangle_clear(b,obs,j,w,low,high,lengths,interior):
 # Require a strict plane separation from EVERY obstacle triangle. The template's
 # connected convex hull must also be exterior, not hidden within a closed solid.
 mesh,lo,hi=physical_index(obs,j);ix=np.flatnonzero(((lo<b[1]+.007)&(hi>b[0]-.007)).all(1))
 if len(ix)>140:return False
 if len(ix):
  a=w[obs[3][j][ix]]
  gap=np.maximum(a.min(1)-high,low-a.max(1))/lengths
  if np.any(gap.max(1)<.007):return False
 box=obs[1][j]
 return bool(np.any(b[0]<box[0]-.007) or np.any(b[1]>box[1]+.007) or exterior(interior,mesh))

def separated(tile,T,b,obs,ids):
 # Existence of a separating plane through the full vertex projection gap proves
 # separation even for a nonconvex, compound obstacle. No proof -> reject.
 points,boxes,names=obs[:3];proof=[];hits=near(b,boxes[ids]);
 if not len(hits):return proof
 normals=np.linalg.solve(T[:3,:3].T,DOTS);lengths=np.linalg.norm(normals,axis=0)
 low,high=tile['support'];offset=T[:3,3]@normals
 for j in ids[hits]:
  w=points[j]@normals-offset;gap=np.maximum(w.min(0)-high,low-w.max(0))/lengths;axis=int(gap.argmax())
  if gap[axis]<.006:
   if not triangle_clear(b,obs,j,w,low,high,lengths,T[:3,3]+T[:3,:3]@tile['mean']):return None
   proof.append(dict(obstacle=names[j],method='all_triangles_and_exterior'));continue
  proof.append(dict(obstacle=names[j],gap_m=float(gap[axis]),normal=(normals[:,axis]/lengths[axis]).tolist()))
 return proof

def fit(old,feet,b,obs,lib,poses,dims):
 span=old[1]-old[0];ctr=old.mean(0)[:2];top=old[1,2];anchors=feet.mean(1)[:,:2];tips=feet[:,1,2]
 limit=min(2.25,.40*span[2]);counts=collections.Counter()
 if min(span)<.12:return None,'small_or_invalid_crown',counts
 box=np.array([np.minimum(old[0],feet[:,0].min(0)),np.maximum(old[1],feet[:,1].max(0))]);ids=near(box,obs[1]);boxes=obs[1][ids]
 # Simultaneously solve feasible plan coverage, vertical retention and the scale-ratio interval.
 upper=np.min(span[:2]/dims[:,:2],1)*.996;lower=np.max(span[:2]/dims[:,:2],1)*.631
 minimum=np.minimum(1.,dims[:,3]);maximum=np.maximum(1.,dims[:,3]);source_h=dims[:,2]
 lower=np.maximum(lower,.651*span[2]/(source_h*minimum*2.648));upper=np.minimum(upper,span[2]*2.648/(source_h*maximum))
 eligible=np.flatnonzero(lower<=upper)
 if not len(eligible):return None,'plan_or_scale_infeasible',counts
 # Each proposal is a legal subset of the old envelope. The apex stays fixed.
 # Bias toward the original size and low distortion before trying shifted fits.
 ix=np.tile(eligible,4);alpha=np.repeat([1.,.70,.37,0.],len(eligible));hscale=lower[ix]+alpha*(upper[ix]-lower[ix]);size=dims[ix,:2]*hscale[:,None]
 ideal=span[2]/source_h[ix];ratio=np.maximum(ideal,hscale*maximum[ix])/np.minimum(ideal,hscale*minimum[ix]);score=np.log(ratio)*.27-np.log(np.prod(size/span[:2],1))+.05*np.abs(np.log(dims[ix,3]))
 grounds={};allground=b.max_height(old);order=np.argsort(score,kind='stable');trials=0
 for index in order:
  i=ix[index];key,mat,mid,_=poses[i];tile=lib[key];s=hscale[index];height=source_h[i];delta=.5*size[index];translation_slack=(span[:2]*.5-delta)*.90
  baseline=max(old[0,2],top-2.648*minimum[i]*s*height);maxbase=min(top-.651*span[2],top-s*maximum[i]*height/2.648,float(tips.min())+limit-.001)
  if baseline>maxbase:counts['distortion_or_stem_reach']+=1;continue
  A=mat*s;inv=np.linalg.inv(A);center0=ctr-mid*s
  for shift in SHIFTS:
   trials+=1
   if trials>630:counts['bounded_search']+=1;return None,counts.most_common(1)[0][0],counts
   center=ctr+translation_slack*shift;offset=center0+translation_slack*shift
   lo=center-delta;hi=center+delta
   # Resolve stem contact on the actual template, not its bbox.
   loc=(anchors-offset)@inv.T;fractions=[]
   for xy in loc:
    hit=tile['bvh'].ray_cast(Vector((float(xy[0]),float(xy[1]),-.02)),Vector((0,0,1)))[0]
    if hit is None:break
    fractions.append(hit.z/height)
   if len(fractions)!=len(tips):counts['stem_misses_template']+=1;continue
   allow=baseline;cap=maxbase
   for q,tip in zip(fractions,tips):
    if q>=1.:cap=-math.inf;break
    allow=max(allow,(tip-.649-top*q)/(1-q));cap=min(cap,(tip+limit-.001-top*q)/(1-q))
   if cap<allow:counts['stem_contact_or_distortion']+=1;continue
   if allground is not None and allground+2.006<=allow:ground=allground
   else:
    ij=np.floor((np.stack([lo,hi])-b.origin)/b.step+np.array([[-1.e-8],[1.e-8]])).astype(int);k=tuple(ij.ravel())
    if k not in grounds:grounds[k]=b.max_height(np.stack([lo,hi]))
    ground=grounds[k]
   if ground is None:counts['missing_ground']+=1;continue
   base=max(allow,ground+2.006)
   if base>cap:counts['terrain_clearance_or_reach']+=1;continue
   # If a low solid lies under the crown, the stem may legally reach a slightly higher crown.
   limits=[base];under=near(np.array([[*lo,base],[*hi,top]]),boxes)
   if len(under):
    raised=max(boxes[under,1,2])+.007
    if base<raised<=cap:limits.append(raised)
   for bot in limits:
    zscale=(top-bot)/height;T=np.eye(4);T[:2,:2]=A;T[:2,3]=offset;T[2,2]=zscale;T[2,3]=bot
    bb=np.array([[*lo,bot],[*hi,top]])
    proof=separated(tile,T,bb,obs,ids)
    if proof is None:counts['physical_solid_unseparated']+=1;continue
    depths=np.array(fractions)*(top-bot)+bot-tips;extension=np.maximum(0.,depths+.018)
    if np.any(extension>0) and len(ids):
     for foot,extra in zip(feet,extension):
      if extra<=0:continue
      add=foot.copy();add[0,2]=foot[1,2];add[1,2]+=extra
      if any(not free_box(add,obs,ids[j]) for j in near(add,boxes)):break
     else:extra=0
     if extra>0:counts['stem_extension_solid_overlap']+=1;continue
    return dict(prototype=key,matrix=T.tolist(),terrain_upper_bound_m=float(ground),stem_join_offset_m=depths.tolist(),extensions=extension.tolist(),separation=proof,trials=trials),None,counts
 return None,counts.most_common(1)[0][0] if counts else 'no_feasible_pose',counts

def install(scene,tag,stems,fit,tile,md):
 matrix=Matrix(fit['matrix']);label=bpy.data.materials['来源 1 · inferred'];data=tile['mesh']
 if data is None:
  data=tile['mesh']=BASE['mesh_from_prototype'](tile['v'],tile['f'],tile['palette'],tile['meta'],md['material_names'].index('canopy'))
  for slot in data.materials:slot['evidence_code']=1
  if 'source_binary_sha256' in tile['meta']:data['source_binary_sha256']=tile['meta']['source_binary_sha256']
 for prefix in ('','EV_'):
  obj=scene.objects[prefix+tag];BASE['change_display_geometry'](obj,data,matrix)
  obj['display_template']=fit['prototype'];obj['display_geometry_source']='inferred';obj['original_rt_shape']=fit['rt_shape'];obj['lower_clearance_m']=float(matrix[2][3]-fit['terrain_upper_bound_m']);obj['r3_green']=True
  if prefix:
   for slot in obj.material_slots:slot.link='OBJECT';slot.material=label
  for row,extra in zip(stems,fit['extensions']):
   if extra<=0:continue
   ob=scene.objects[prefix+row['id']];z0=row['bbox_m'][0][2];h=row['bbox_m'][1][2]-z0;reach=Matrix.Identity(4);reach[2][2]=1.+extra/h;reach[2][3]=-extra*z0/h
   BASE['change_display_geometry'](ob,ob.data,reach@BASE['object_matrix'](ob));ob['display_geometry_source']='inferred';ob['display_stem_extension_m']=extra;ob['original_rt_shape']=row['shape_id']

def apply(site):
 scene=bpy.context.scene
 if not isinstance(site,str) or scene.get('site')!=site or Path(site).name!=site:raise ValueError('site mismatch')
 folder=R/'assembled_d5'/site;md=load(folder/'rt/manifest.json');old=load(folder/'trees.json');s=old['summary'];assert s['site']==md['site']==site
 fallback={k:v for k,v in old['objects'].items() if v['status']=='fallback'};assert len(fallback)==s['fallbacks']
 summary=dict(site=site,total=s['total'],d5_natural=s['replaced'],d5_fallback=len(fallback),added=0,remaining=len(fallback),natural=s['replaced'],decisions={},usage_added=collections.Counter(),remaining_reasons=collections.Counter(),new_fixtures=0,rt='unchanged D5 envelope')
 if not fallback:return summary
 stems=collections.defaultdict(list);by={x['id']:x for x in md['objects']}
 for x in by.values():
  if x['kind']=='trunk':stems[md['entities'][x['entity']]['meta']['parent']].append(x)
 for view in scene.view_layers:view.update()
 terrain=terrain_envelope(scene,folder,md);lib,poses,dims=library(scene);obs=obstacles(scene)
 for tag,previous in fallback.items():
  row=by[tag];target=np.array(row['bbox_m']);children=stems[tag];o=scene.objects[tag];assert o.get('kind')=='canopy'
  if o.get('display_template'):raise ValueError('requires D5 fallback, already modified '+tag)
  assert np.max(np.abs(bounds(world(o)[0])-target))<.0008
  if not children or previous['reason'] in ('missing_prior_clearance','missing_registered_stem'):raise ValueError('missing D5 registration')
  feet=np.array([x['bbox_m'] for x in children]);assert all(np.max(np.abs(bounds(world(scene.objects[x['id']])[0])-ft))<.0008 for x,ft in zip(children,feet))
  fit0,why,counts=fit(target,feet,terrain,obs,lib,poses,dims)
  entry=dict(d5_reason=previous['reason'],original_box=target.tolist(),reject_trials=counts);summary['decisions'][tag]=entry
  if fit0 is None:
   entry.update(status='fallback',reason=why);summary['remaining_reasons'][why]+=1;continue
  tile=lib[fit0['prototype']];entry.update(fit0,status='display_candidate',rt_shape=row['shape_id'],source='inferred',source_sha=tile['meta']['source_sha256'],stem_extension_m={x['id']:e for x,e in zip(children,fit0['extensions'])})
  install(scene,tag,children,entry,tile,md);summary['added']+=1;summary['usage_added'][entry['prototype']]+=1
 for view in scene.view_layers:view.update()
 summary['natural']+=summary['added'];summary['remaining']-=summary['added'];scene['crown_shapes']=json.dumps(collections.Counter(s['usage'])+summary['usage_added'],sort_keys=True)
 return summary
