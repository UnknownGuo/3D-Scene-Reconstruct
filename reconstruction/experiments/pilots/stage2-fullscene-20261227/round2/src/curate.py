import json, numpy as np, trimesh,sys,subprocess,hashlib
from pathlib import Path
from core import sha,req,save
from crown_proxy import topology

def cgal(v,f):
 text='OFF\n%d %d 0\n'%(len(v),len(f))+''.join('%.17g %.17g %.17g\n'%tuple(p)for p in v)+''.join('3 %d %d %d\n'%tuple(t)for t in f)
 out=subprocess.run([str(Path(__file__).resolve().parents[1]/'checks/cgal')],input=text,text=True,capture_output=True)
 if out.returncode:return dict(valid=False,exit=out.returncode,detail=out.stderr[:150])
 closed,intersect=map(int,out.stdout.split());return dict(valid=True,closed=bool(closed),intersect=bool(intersect))

def curate(p,d):
 z=np.load(p);m=json.loads(str(z['meta']));obj=trimesh.Trimesh(z['v'],z['f'],process=False);keep=max(obj.split(only_watertight=False),key=lambda x:x.area);v=keep.vertices.copy();f=keep.faces.astype('i4');lo=v.min(0);hi=v.max(0);v-=np.r_[.5*(hi[:2]+lo[:2]),lo[2]];v=v.astype('f4');t=topology(f,len(v));q=cgal(v,f);req(keep.is_volume and not any(t.values()) and q['valid'] and q['closed']and not q['intersect'],'invalid crown: '+str(q));palette=np.digitize(v[f,2].mean(1),np.quantile(v[f,2].mean(1),[.22,.48,.73])).astype('u1');m.update(topology=t,check=q,parentsha=sha(p),removed_detached_faces=len(obj.faces)-len(f),vertices=len(v),triangles=len(f),normalized_extent_m=np.ptp(v,axis=0).tolist());np.savez_compressed(d/p.name,v=v,f=f,color_index=palette,meta=json.dumps(m,ensure_ascii=False));save(d/(p.stem+'.json'),dict(m,sha256=sha(d/p.name)));print(p.name,len(f),q,flush=True)
if __name__=='__main__':
 d=Path(sys.argv[2]);d.mkdir(parents=True,exist_ok=False)
 for p in sorted(Path(sys.argv[1]).glob('*.crown.npz')):curate(p,d)
