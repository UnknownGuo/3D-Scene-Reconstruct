"""Independent RC5 run roots. No access to raw photos except authorized modeling paths."""
import csv,datetime,hashlib,json,math,os,re,sys,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
P=Path(__file__).resolve().parents[2]
SITES=('reservoir','village_farm','b_block')
def load(p):return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_suffix(p.suffix+'.part');t.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v)));t.replace(p)
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(cond,msg):
 if not cond:raise ValueError(msg)
def cfg(s):
 check(s in SITES,'site');return load(P/f'configs/site_{s}.json')
def base(s):return P/'runs'/s
def freeze(s):return load(P/cfg(s)['freeze_path'])
def work(s,batch='rc5-dev'):
 check(bool(re.fullmatch('rc5-[a-zA-Z0-9_-]+',batch)),'unsafe batch')
 q=base(s)/batch;check(not q.is_symlink(),'output alias');return q
def rect(s):
 r=cfg(s)['block_rect_xy_m_local'];f=freeze(s);check(r==(f.get('rect_xy_m') or f.get('rect_xy_m_audit_frame')),'ROI mismatch');return r
def model(s):
 a=freeze(s)['photos']
 return {x['rel_path'].replace('/','__'):x for x in a if x['group']=='modeling'}
def paths(s,names):
 # Validate the entire job before returning any path. No backup pixel or file reads.
 m=model(s);check(len(set(names))==len(names) and all(k in m for k in names),'not exclusively modeling')
 root=Path(cfg(s)['photos_root']).expanduser().resolve()
 out=[]
 for n in names:
  f=root/m[n]['rel_path'];check(f==f.resolve() and f.is_relative_to(root),'invalid modeling path');out.append(f)
 return out
def quant(x):
 a=np.asarray(x,float);a=a[np.isfinite(a)]
 return dict(n=len(a),p50_p90_max=np.round(np.percentile(a,[50,90,100]),5).tolist() if len(a) else None)
def camcenter(R,t):return -(np.asarray(R).T@np.asarray(t).reshape(3))
def grid(xy,origin,g=.5):return np.floor((np.asarray(xy)-origin)/g).astype(np.int64)
def now():return datetime.datetime.now().astimezone().isoformat()
def mapping(s,root):
 prev=base(s)
 if root==work(s):
  t=prev/'t06_r1'; d=t/'from5090' if (t/'from5090/sparse').exists() else t/'dense'
  stage=prev/'t05_r1'/'stage'
 else:
  d=root/'dense';stage=root/'stage'
 rename=load(stage/'name_map.json') if (stage/'name_map.json').exists() else {}
 names={p.name:rename.get(p.name,p.name) for p in sorted((d/'images').glob('*.JPG'))}
 check(len(names)>0,'no dense frames');paths(s,list(names.values()))
 return d,names
def dense(s,root):
 d,mp=mapping(s,root)
 cloud=d/'fused.ply' if (d/'fused.ply').exists() else d.parent/'fused.ply'
 dep=d/'stereo/depth_maps' if (d/'stereo/depth_maps').exists() else d/'depth_maps'
 return d,mp,cloud,dep
def cloud_xyz(p):
 from plyfile import PlyData
 q=PlyData.read(p)['vertex'];return np.stack([q[k] for k in 'xyz'],1)
def roi(p,r):
 x0,x1,y0,y1=r;return (p[:,0]>=x0)&(p[:,0]<x1)&(p[:,1]>=y0)&(p[:,1]<y1)
