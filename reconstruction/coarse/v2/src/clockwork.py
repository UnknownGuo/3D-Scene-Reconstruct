"""Bound input and train-only checks shared by inference and geometry. No imports from evaluation."""
import os,hashlib,json, csv
from pathlib import Path
import numpy as np,cv2
V=Path(os.environ['V']); C=Path(os.environ['C']); M=Path(os.environ['M'])
def get(f):return json.loads(Path(f).read_text())
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as f:
        for b in iter(lambda:f.read(1<<21),b''):h.update(b)
    return h.hexdigest()
def dump(f,x):
    f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
    t=f.with_suffix(f.suffix+'.tmp')
    t.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist() if isinstance(a,(np.ndarray,np.generic)) else str(a)))
    t.replace(f)
cfg=Path(os.environ['SCENE_CONFIG'])
conf=get(cfg);id_=conf['id'];before=C/'work'/id_; wk=V/'work'/id_
def loc(name):return Path(conf[name]).expanduser()
ev=get(before/'evidence.json')
if sha(cfg)!=ev['config']:raise RuntimeError('reference input changed')
source=loc('root')/'semantic/verified_seg';meta=get(source/'index.json')
cams=get(before/'train.json')
def train_check():
    rows=list(csv.DictReader(loc('split').read_text(encoding='utf-8-sig').splitlines()))
    tr={i['global_index']:i for i in rows if i['split']=='train'}
    if not (set(tr)==set(cams) and len(tr)==ev['split']['train'] and all(Path(cams[k]['file']).name==i['filename'] for k,i in tr.items()) and set(meta['receipts'])=={'seg_'+k for k in tr}):raise RuntimeError('train inventory mismatch')
train_check()
def path(gi):
    k=str(gi)
    if k not in cams:raise ValueError('not train')
    f=source/id_/('seg_'+k+'.json');return f
def receipt(gi):
    f=path(gi);d=f.with_suffix('.done.json');r=get(d)
    if not(sha(d)==meta['receipts'][f.stem] and r['image']==cams[str(gi)]['file'] and sha(f)==r['json_sha256'] and r['config_sha256']==meta['config_sha256'] and r['global_index']==int(gi)):raise ValueError('bad segmentation binding')
    return r
def rgb(gi):
    r=receipt(gi)
    x=np.frombuffer((loc('photos')/r['image']).read_bytes(),'u1')
    if hashlib.sha256(x).hexdigest()!=r['source_sha256']:raise ValueError('source bytes changed')
    img=cv2.imdecode(x,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    c=cams[str(gi)]
    if img.shape[:2]!=(c['h'],c['w']):raise ValueError('resolution')
    return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
def proj(xyz,cam):
    v=(np.asarray(xyz,dtype=float)-cam['C'])@np.array(cam['R']).T
    k=np.array(cam['K'])
    maxr=1.28*np.hypot(max(k[0,2],cam["w"]-k[0,2])/k[0,0],max(k[1,2],cam["h"]-k[1,2])/k[1,1])
    ok=(v[:,2]>0)&(np.linalg.norm(v[:,:2],axis=1)<=maxr*v[:,2])
    uv=np.full((len(v),2),np.nan)
    if ok.any():uv[ok]=cv2.projectPoints(v[ok].reshape(-1,3),np.zeros(3),np.zeros(3),k,np.array(cam['D']))[0].reshape(-1,2)
    return uv,v[:,2]
cv2.setNumThreads(2)
