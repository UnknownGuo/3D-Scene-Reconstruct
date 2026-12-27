from pathlib import Path
import numpy as np
import os,json,re,hashlib,collections
import exchange
E=Path(os.environ['E'])
P=Path(os.environ['P'])
M44=Path(os.environ['M44'])
ASSETS=Path(os.environ['PIPE'])/'assets/vehicles'
SITES=os.environ['SITES'].split()
OUT=E/'out'
lib=E/'library'
TERRAIN=P/'terrain/out'
CONTEXT=P/'buildings/base'
OVERLAY=None
BRANCHES=[CONTEXT,P/'buildings/finalfit/base']
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_text())
def dump(p,v):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix(p.suffix+'.partial')
 t.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1,default=exchange.default)+'\n');t.replace(p)
def world(v,M):return np.asarray(v)@M[:3,:3].T+M[:3,3]
def oid(x):
 k=x['props'].get('object_id',x['props'].get('uid',x['name'].split()[0]))
 assert re.fullmatch('[VT][0-9]+',k),k
 return k
def tag(x):
 v=x['props'].get('template') or x['mesh'].removeprefix('template_')
 assert v in ('sedan','suv','pickup','van','mpv','box_truck','flatbed','bus','tracked'),v
 return v
def raw(site):
 p=P/'inputs'/site;return load(p/'raw.json'),np.load(p/'raw.npz')
def rows(data,letter):
 return [x for x in data['objects'] if re.match(letter+'[0-9]',x['name']) and x['props'].get('status')!='candidate' and '.candidate' not in x['name']]
def original(x,z,name):return z[x['key']+'_'+name]
def contacts(t):
 if t=='tracked':return np.array([[-2.62,-.965,0],[1.05,-.965,0],[-2.62,.965,0],[1.05,.965,0]])
 with np.load(ASSETS/(t+'.npz')) as a:return a['contacts']
def setup():
 veh={}
 for s in SITES:
  data,z=raw(s);info={}
  for x in rows(data,'V'):
   kind=tag(x);M=original(x,z,'matrix').astype(float);c=contacts(kind)
   pts=world(c,M)
   info[oid(x)]=dict(kind=kind,xyz=pts,center=M[:3,3],matrix=M,source_bbox=x['bbox'],
       normal=M[:3,2]/np.linalg.norm(M[:3,2]),original_plane_offset=float(M[2,3]),source_key=x['key'])
  veh[s]=info
  print(s,'vehicles',len(info),'trees',len(rows(data,'T')),'candidate only',sum('.candidate'in x['name'] and x['name'][0] in 'VT'for x in data['objects']))
  z.close()
 dump('wheel_priors.json',veh)
if __name__=='__main__':setup()
