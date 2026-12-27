"""Create a licensed, verified normalized fixture cache. Never modifies D5 or the legacy cache."""
import sys,json,hashlib
from pathlib import Path
G=Path(__file__).resolve().parent; R=G.parents[1]/'round2'
sys.path[:0]=[str(R/'src'),str(R/'fixtures'),str(R/'fixtures/vendor'),str(R.parent/'assets')]
from source import acquire
from library_fx import normalize,clean,SPECS
from curate import cgal
from core import sha,load,save
from catalog import sample
import numpy as np,trimesh as tm,fast_simplification as fs
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
raw=G/'raw';dest=G/'clean';raw.mkdir(exist_ok=True);dest.mkdir(exist_ok=True)

def normalized(kind):
 if kind!='fire_hydrant':
  j=normalize(kind,raw,online=False)
  assert j['sha256']==load(R/'fixtures/models'/(kind+'.json'))['sha256']
  return j
 rec,p=acquire('fire_hydrant','gltf',G/'cc0',True)
 # The package includes two complete units (aged and clean). Only the clean unit with caps is registered.
 sc=tm.load_scene(p,skip_materials=True);pieces=[];names=[]
 for n in sorted(sc.graph.nodes_geometry,key=lambda x:sc.graph[x][1]):
  T,g=sc.graph[n];
  if T[0,3]>=0:continue
  pieces.append(sc.geometry[g].copy().apply_transform(T));names.append(g)
 assert set(names)=={'Cylinder.001','Cylinder.024','Cylinder.025','Cylinder.025_1','Cylinder.026','Cylinder.026_1','BezierCurve.040'}
 mesh=tm.util.concatenate(pieces);mesh.merge_vertices(digits_vertex=6);clean(mesh)
 v=mesh.vertices[:,[0,2,1]].copy();v[:,1]*=-1.;o=(v.min(0)+v.max(0))*.5;o[2]=v[:,2].min();v-=o
 p0=raw/(kind+'.npz');np.savez_compressed(p0,v=v,f=mesh.faces.astype('i4'))
 j=dict(id=rec['id'],kind=kind,provider=rec['provider'],authors=rec['authors'],license=rec['license'],link=rec['page'],terms=rec['terms_url'],source_lock=str(p.parent/'asset-lock.json'),selected_geometry=names,material='metal',units='m',up='+Z',origin='bottom center',axis='glTF +Z to -Y',dimensions=np.ptp(v,0),sha256=sha(p0));save(p0.with_suffix('.json'),j);return j

def seal(kind,h,budget):
 info=normalized(kind);p=raw/(kind+'.npz');a=np.load(p);dim=np.ptp(a['v'],0)
 assert info['license']=='CC0-1.0' and sha(p)==info['sha256']
 print('raw',kind,len(a['f']),dim,flush=True)
 # Use the D5 sampler without changing any source path. Retain only non-trivial closed pieces.
 mask=ndi.binary_fill_holes(ndi.binary_closing(sample(a,h),iterations=2))
 field=ndi.gaussian_filter(ndi.binary_fill_holes(ndi.gaussian_filter(mask.astype('f4'),.92)>.225).astype('f4'),.78)
 v,f,_,_=marching_cubes(field,.47,allow_degenerate=False);v*=h;mesh=tm.Trimesh(v,f,process=False)
 pieces=sorted(mesh.split(only_watertight=False,repair=False),key=lambda x:-x.area)
 keep=[x for x in pieces if x.area/mesh.area>.001 and x.is_watertight];solid=tm.util.concatenate(keep);solid.fix_normals(multibody=True)
 for effort in [7,5,3,1]:
  u,t=fs.simplify(solid.vertices,solid.faces,target_count=min(budget,len(solid.faces)),agg=effort);u=(u-u.min(0))*dim/np.ptp(u,axis=0)-np.r_[dim[:2]*.5,0.];u=u.astype('f4');t=t.astype('i4');q=cgal(u,t)
  final=tm.Trimesh(u,t,process=False)
  if q==dict(valid=True,closed=True,intersect=False) and final.is_volume:break
 else:raise ValueError((kind,q))
 out=dest/p.name;np.savez_compressed(out,v=u,f=t);delta=tm.proximity.closest_point(final,a['v'])[1];info.update(parent_sha=sha(p),method='D5 sample+close + isosurface + QEM + original extents; CGAL checked',topology=q,registration='sandbox only; closed derived template',pitch_m=h,surface_fraction=solid.area/mesh.area,components_before=len(pieces),selected_components=len(keep),faces=len(t),vertices=len(u),sha256=sha(out),source_vertices_to_surface_p90_m=float(np.quantile(delta,.90)),source_lock_sha256=sha(Path(info['source_lock'])))
 save(out.with_suffix('.json'),info);print(kind,info['sha256'],q,len(t),info['surface_fraction'],info['source_vertices_to_surface_p90_m'],flush=True)
if __name__=='__main__':
 for k,h,n in [('fire_hydrant',.0045,4000),('gate',.006,8200),('picnic_table',.011,4400),('bench',.006,2400)]:
  if not sys.argv[1:] or k in sys.argv[1:]:seal(k,h,n)
