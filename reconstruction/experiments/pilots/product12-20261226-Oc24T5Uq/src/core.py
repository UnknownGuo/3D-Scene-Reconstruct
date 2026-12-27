"""Shared paths, site descriptors and file integrity helpers."""
from pathlib import Path
import os,json,hashlib,shutil
import numpy as np
from exchange import default
P=Path(__file__).resolve().parents[1]
PIPE=Path(os.environ['PIPE']);ROOT=PIPE.parent
SIX=Path(os.environ['SIX']);M44=Path(os.environ['M44']);A=Path(os.environ['A'])
def load(path):return json.loads(Path(path).read_text(encoding='utf8'))
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    f=p.with_suffix(p.suffix+'.new'+str(os.getpid()))
    f.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1,default=default)+'\n',encoding='utf8')
    f.replace(p)
def sha(p):
    with open(p,'rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
sites=load(P/'inputs/sites.json')
if list(sites)!=os.environ['SITES'].split():raise ValueError('site roster mismatch')
def req(condition,why):
    if not condition:raise ValueError(why)
def total(v):
    a=np.asarray(v,dtype=float).reshape(-1)
    return dict(n=int(a.size),p50=float(np.median(a)),p90=float(np.percentile(a,90)),max=float(a.max()))if a.size else dict(n=0)
def location(site):
    q=load(P/'inputs'/site/'raw.json')
    sh=q['props'].get('offset',q['props'].get('local_origin_m'))
    if not isinstance(sh,list):raise ValueError('missing anchor')
    r=np.array(sh,dtype=float);req(r.shape==(3,)and q['unit']==1.,'non-metric')
    return r
def training(site):
    job=load(SIX/site/'job.json');req(np.array_equal(job['offset'],location(site)),'offset')
    fs=job['frames'];meta={x['name']:x for x in fs if x['role']=='modeling'}
    q=load(PIPE/job['geometry'])['frames'];req(len(meta)==len(fs)==len(q)and set(meta)=={r['name']for r in q},'unregistered views')
    return job,q,meta
def a_frames():
    frame=load(ROOT/'coarse/work/A/train.json')
    import csv
    c=load(ROOT/'coarse/configs/area_A.json')
    with Path(c['split']).expanduser().open(encoding='utf-8-sig',newline='')as r:
        keys={v['relative_path']for v in csv.DictReader(r)if v['split']=='train'}
    req(len(frame)>0 and len({r['file'] for r in frame.values()})==len(frame)and all(r['file']in keys for r in frame.values()),'protected frame')
    return c,frame
