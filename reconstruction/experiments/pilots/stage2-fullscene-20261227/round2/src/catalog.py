from core import *
import sys,trimesh as tm
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from curate import cgal
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'fixtures/vendor'));import fast_simplification as fs
# Rasterise using the shortest triangle edge as inner traversal. Do not create millions of zero-area subdivisions on poles.
def sample(a,h):
 v=a['v'];f=a['f'];low=v.min(0);dim=np.ceil(np.ptp(v,axis=0)/h).astype(int)+12;mask=np.zeros(dim,bool)
 for t in v[f]:
  lens=np.linalg.norm(t-np.roll(t,-1,axis=0),axis=1);i=np.argmin(lens);a,b,c=np.roll(t,-i,axis=0);n=int(np.ceil(lens.max()*1.9/h))+1;m=int(np.ceil(lens.min()*1.9/h))+1;u=np.linspace(0.,1.,n)[:,None,None];edge=np.linspace(a,b,m);loc=((c-low)+(edge-c)*u)/h+5.;ii=np.rint(loc.reshape(-1,3)).astype(int);mask[tuple(ii.T)]=1
 return mask

def clean(k,h,n,root):
 p=R/'fixtures/models'/(k+'.npz');q=load(p.with_suffix('.json'));req(sha(p)==q['sha256'],'template drift');a=np.load(p);mask=sample(a,h);mask=ndi.binary_closing(mask,iterations=2);mask=ndi.binary_fill_holes(mask);sm=ndi.gaussian_filter(mask.astype('f4'),.92);m=ndi.binary_fill_holes(sm>.225);sm=ndi.gaussian_filter(m.astype('f4'),.78);v,f,_,_=marching_cubes(sm,.47,allow_degenerate=False);v*=h;geom=tm.Trimesh(v,f,process=False);parts=geom.split(only_watertight=False,repair=False);parts.sort(key=lambda x:-x.area) if isinstance(parts,list)else None;parts=sorted(parts,key=lambda x:-x.area);main=parts[0];print(k,'pieces',len(parts),'area fractions',np.round([i.area/geom.area for i in parts[:4]],3),main.extents.round(2),flush=True)
 keep=[x for x in parts if x.area/geom.area>.001 and x.is_watertight];mesh=tm.util.concatenate(keep);mesh.fix_normals(multibody=True);vv=mesh.vertices;ff=mesh.faces;src=np.ptp(a['v'],axis=0)
 for effort in (7,5,3,1):
  u,t=fs.simplify(vv,ff,target_count=min(n,len(ff)),agg=effort);u=(u-u.min(0))*src/np.ptp(u,axis=0)-np.r_[src[:2]*.5,0.];t=t.astype('i4');test=cgal(u.astype('f4'),t)
  if test.get('valid')and test['closed']and not test['intersect']:break
  print('retry',k,effort,test,flush=True)
 else:raise ValueError('repair failed '+k)
 path=root/p.name;np.savez_compressed(path,v=u,f=t);error=cKDTree(a['v']).query(u)[0];sample_err=tm.proximity.closest_point(tm.Trimesh(u,t,process=False),a['v'])[1];info=dict(q,parent_sha=sha(p),method='conservative raster + close + signed isosurface + topology-checked QEM, source bounds reinstated',pitch_m=h,selected_components=len(keep),components_before=len(parts),surface_fraction=mesh.area/geom.area,topology=test,source_vertices_to_surface_m=total(sample_err),sha256=sha(path),faces=len(t),vertices=len(u),dimensions=src);save(path.with_suffix('.json'),info);print(k,len(t),test,info['source_vertices_to_surface_m'],flush=True)
if __name__=='__main__':
 root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=False)
 for k,h,n in [('lamp',.008,3100),('pole',.009,1500),('post',.005,440),('fence',.006,900),('low_bench',.006,2800)]:clean(k,h,n,root)
