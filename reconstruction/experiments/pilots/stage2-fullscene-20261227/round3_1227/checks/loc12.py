from pathlib import Path
import bpy,sys,numpy as np,json,hashlib,collections
from mathutils import Vector
X=Path(__file__).resolve().parents[1];d=X/'review11/locator12';d.mkdir(exist_ok=True);H=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();s=bpy.context.scene;site=s['site'];bpy.context.window.view_layer=s.view_layers[0];s.view_layers[0].update();deps=bpy.context.evaluated_depsgraph_get();group=sys.argv[sys.argv.index('--')+1];out={}
for folder in ['joint_view','detail8']:
 for t in json.loads((X/'private'/folder/'registry.json').read_text()):
  if t['site']!=site:continue
  tag=t['key'];name=t.get('feature') or 'Terrain';C=np.array(t['C']);K=np.asarray(t['K']);R=np.asarray(t['R']);M=R.T@np.linalg.inv(K);xyz=np.array(t['xyz']);W,Ht=t['size'];q=K@R@(xyz-C);assert q[2]>0;xy=q[:2]/q[2];O=Vector(C);points=[];hits=[];errors=[];gaps=[];count=collections.Counter()
  for dx in np.arange(-8,9)*4:
   for dy in np.arange(-8,9)*4:
    uv=xy+[dx,dy]
    if np.any(uv<0)or uv[0]>=W or uv[1]>=Ht:continue
    v=Vector(M@np.r_[uv,1.]).normalized();xx=K@R@np.array(v);errors.append(float(np.linalg.norm(xx[:2]/xx[2]-uv)));hit,p,n,i,o,_=s.ray_cast(deps,O,v,distance=3000.);key=o.name if hit else 'sky';count[key]+=1
    if dx==0 and dy==0:center=key;gap=float((p-O).length-np.linalg.norm(xyz-C))if hit else None
  assert len(errors)>0 and 0<=xy[0]<W and 0<=xy[1]<Ht;out[tag]=dict(locator=name,center=center,target_count=count[name],terrain=count['Terrain'],n=sum(count.values()),reprojection=max(errors),xy=xy.tolist(),delta=gap,top=dict(count.most_common(4)),pose=t['pose_hash'])
p=d/(site+'_'+group+'.json');assert not p.exists();p.write_text(json.dumps(dict(rows=out,sha=H(bpy.data.filepath),code=H(__file__)),allow_nan=False));print('LOCATOR',site,group,len(out),flush=True)