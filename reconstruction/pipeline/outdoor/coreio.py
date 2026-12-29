import shutil
from pathlib import Path
import sys,os,json,hashlib,time,subprocess,contextlib,fcntl,re,math
import numpy as np
X=Path(__file__).resolve().parent
P=X.parent
U=Path(os.environ.get("U",P.parent/"public_uav")).resolve()
V=Path(os.environ.get('RECON_PYTHON',sys.executable))
GP=Path(os.environ.get('RECON_SEG_PYTHON',os.environ.get('RECON_PYTHON',sys.executable)))
BL=Path(os.environ.get('RECON_BLENDER',shutil.which('blender') or 'blender'))
COL=Path(os.environ.get('RECON_COLMAP',shutil.which('colmap') or 'colmap'))
os.umask(0o077)
def require(ok,msg):
    if not ok:raise ValueError(str(msg))
def load(p):return Path(p).read_text() and json.loads(Path(p).read_text())
def conv(v):
    if isinstance(v,Path):return str(v)
    if isinstance(v,(np.generic,np.ndarray)):return v.tolist()
    raise TypeError(str(type(v)))
def save(p, d):
    """Publish JSON without opening any pre-existing temporary path for writing."""
    from tempfile import NamedTemporaryFile

    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(d, indent=1, allow_nan=False, ensure_ascii=False, default=conv)
    pending = NamedTemporaryFile(dir=p.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with pending:
            pending.write(data)
        Path(pending.name).replace(p)
    finally:
        Path(pending.name).unlink(missing_ok=True)


def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def outputs_match(root, recorded, expected):
    """The caller defines the complete set of outputs, including explicit empty sets."""
    if not isinstance(recorded, dict) or recorded.keys() != set(expected):
        return False
    return all((root / name).is_file() and sha(root / name) == digest
               for name, digest in recorded.items())


def frame_index(rows, expected, label):
    """Index a complete, one-to-one frame ledger without discarding duplicate rows."""
    require(isinstance(rows, list), 'invalid frame list in ' + label)
    names = set(expected)
    require(len(names) == len(expected), 'duplicate camera in ' + label)
    result = {}
    for row in rows:
        require(isinstance(row, dict) and isinstance(row.get('name'), str),
                'invalid frame entry in ' + label)
        name = row['name']
        require(name in names, 'foreign frame in ' + label)
        require(name not in result, 'duplicate frame in ' + label)
        result[name] = row
    require(result.keys() == names, 'missing frame in ' + label)
    return result


def map_payload_offset(stream, width, height, channels):
    """Return the byte position following COLMAP's three ASCII dimension fields."""
    prefix = stream.read(96)
    fields = prefix.split(b'&', 3)
    expected = (width, height, channels)
    require(len(fields) == 4 and min(expected) > 0 and tuple(map(int, fields[:3])) == expected,
            'unexpected dimensions ' + str(stream.name))
    return len(prefix) - len(fields[3])


def stamp():return time.strftime('%Y-%m-%dT%H:%M:%S%z')
def fingerprint(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,default=conv).encode()).hexdigest()
def log(*args):print(stamp(),*args,flush=True)
def stats(v):
    v=np.asarray(v);v=v[np.isfinite(v)]
    return None if not v.size else dict(n=v.size,p50=float(np.median(v)),p90=float(np.percentile(v,90)),max=float(v.max()))
def path_for(task,run='first'):
    for s in [task,run]:require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,62}',s),'invalid key')
    q=X/'jobs'/task/run;require(q.resolve()==q,'unsafe work path');return q
@contextlib.contextmanager
def exclusive(root,key):
    root.mkdir(exist_ok=True,parents=True)
    with (root/('.'+key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
def safe_run(cmd,logfile,env=None,cwd=None,*,binding=None):
    log('run',*[str(v) for v in cmd][:8]);t=time.time()
    with open(logfile,'ab') as f:
        r=subprocess.run(list(map(str,cmd)),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,env=env,cwd=cwd)
    info=dict(time=stamp(),cmd=list(map(str,cmd)),exit=r.returncode,duration=time.time()-t)
    if binding is not None:
        info["binding"] = binding
    with open(str(logfile)+'.steps','a') as f:f.write(json.dumps(info)+'\n')
    if r.returncode:raise RuntimeError((str(logfile),r.returncode))
    return info
@contextlib.contextmanager
def gpu():
    guard=P/'v6n1912/control/gpu.lock'
    fallback=X/'outdoor.gpu.lock'
    with (guard.open('r') if guard.exists() else fallback.open('a')) as f:
        t0=time.time()
        while True:
            fcntl.flock(f,fcntl.LOCK_EX)
            mem=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
            if not busy and mem<400:break
            fcntl.flock(f,fcntl.LOCK_UN)
            log('GPU busy, yielding',mem);time.sleep(30)
        log('GPU lock',mem,'MiB already used, waited',round(time.time()-t0))
        yield
def env():
    e=os.environ.copy()
    e.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=':'.join(str(P/k) for k in ['outdoor','src/v5p','src/v5','src/rc5','src']))
    return e
