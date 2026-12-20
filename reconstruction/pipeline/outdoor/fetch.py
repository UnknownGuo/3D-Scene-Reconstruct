"""Fetch pinned public archives into private storage, verify before reading a frame."""
from pathlib import Path
import time,os,sys,socket,ssl,http.client,urllib.parse,hashlib,json,zipfile,concurrent.futures as fut,shutil,fcntl
here=Path(__file__).resolve().parent
base=Path(os.environ.get('U',here.parent.parent/'public_uav'))
sources=json.loads((here/'sources.json').read_text())
sockp=os.environ.get('HF_RELAY')
def get(url,response_range=None):
    for _ in range(7):
        parsed=urllib.parse.urlsplit(url);h=parsed.hostname
        assert parsed.scheme=='https' and h and (h in ('huggingface.co','hf.co') or h.endswith(('.hf.co','.huggingface.co','.amazonaws.com','.xethub.com')))
        hdr={'User-Agent':'outdoor-archive/1.0','Accept-Encoding':'identity','Connection':'close'}
        if response_range:hdr['Range']='bytes=%d-%d'%response_range
        c=http.client.HTTPSConnection(h,timeout=65)
        if sockp:
            sk=socket.socket(socket.AF_UNIX);sk.settimeout(70);sk.connect(sockp)
            c.set_tunnel(h,443);c.sock=sk;c._tunnel()
            c.sock=ssl.create_default_context().wrap_socket(sk,server_hostname=h)
        c.request("GET",urllib.parse.urlunsplit(('','',parsed.path,parsed.query,'')),headers=hdr)
        r=c.getresponse()
        if r.status in (301,302,303,307,308):
            url=urllib.parse.urljoin(url,r.headers['Location']);r.close();c.close();continue
        if response_range:
            if r.status!=206 or not r.headers.get('Content-Range','').startswith('bytes %d-%d/'%response_range):
                raise IOError((r.status,r.headers.get('Content-Range'),h,r.read(160) if r.status!=200 else 'unexpected full response'))
        elif r.status!=200:raise IOError((r.status,h))
        return r
    raise IOError("redirect limit")
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(site):
    repo,version,name,size,expected,n,author=sources[site]
    root=base/site;root.mkdir(parents=True,exist_ok=True)
    lock=open(root/'.fetch.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    src='https://huggingface.co/datasets/'+repo+'/resolve/'+version+'/'
    (root/'SOURCE.json').write_text(json.dumps(dict(url=src+name,sha256=expected,size=size,credit=author,license='CC BY 4.0',count=n),indent=2,ensure_ascii=False))
    print(time.ctime(),site,'start',flush=True)
    for part in ['LICENSE','README.md']+(['manifest.json'] if repo.startswith('AIDroneMap/') else []):
        path=root/part
        if path.is_file():continue
        try:
            with get(src+part) as r:
                data=r.read(2**20)
                if len(data)<20:raise IOError('tiny description')
                path.write_bytes(data)
        except Exception as e:print(site,'sidecar',part,repr(e)[:160],flush=True)
    archive=root/Path(name).name
    if not archive.exists():
        partial=root/(archive.name+'.part')
        done=root/'blocks';done.mkdir(exist_ok=True)
        block=32*1024**2
        chunks=[(j,min(j+block,size)-1) for j in range(0,size,block)]
        fd=os.open(partial,os.O_CREAT|os.O_RDWR,0o600)
        os.ftruncate(fd,size)
        def one(ab):
            a,b=ab
            status=done/str(a)
            if status.is_file() and hashlib.sha256(os.pread(fd,b+1-a,a)).hexdigest()==status.read_text():return
            for retry in range(12):
                try:
                    with get(src+name,ab) as r:
                        buf=r.read(b+1-a)
                        if len(buf)!=b+1-a:raise IOError(('truncated',len(buf)))
                        if os.pwrite(fd,buf,a)!=len(buf):raise IOError('short write')
                        status.write_text(hashlib.sha256(buf).hexdigest())
                        return
                except Exception as e:
                    print(time.ctime(),site,a,retry,repr(e)[:180],flush=True)
                    if retry==11:raise
                    time.sleep(min(45,2**retry))
        start=time.monotonic()
        with fut.ThreadPoolExecutor(max_workers=int(os.environ.get('JOBS','4'))) as pool:
            for i in range(0,len(chunks),16):
                for _ in pool.map(one,chunks[i:i+16]):pass
                print(time.ctime(),site,min(i+16,len(chunks)),len(chunks),'blocks',int(time.monotonic()-start),'s',flush=True)
        os.fsync(fd);os.close(fd)
        if sha(partial)!=expected:raise IOError('digest mismatch, retain partial')
        partial.rename(archive)
    elif archive.stat().st_size!=size or sha(archive)!=expected:raise IOError('existing dataset digest mismatch')
    rows=[];raw=root/'images';raw.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        items=[p for p in z.infolist() if not p.is_dir() and Path(p.filename).suffix.lower() in ('.jpg','.jpeg')]
        if len(items)!=n or len(set(Path(p.filename).name.casefold() for p in items))!=n:raise ValueError("unexpected file set")
        for p in items:
            dst=raw/Path(p.filename).name
            if p.file_size>80*1024**2 or dst.is_symlink():raise ValueError('bad file')
            data=z.read(p)
            dig=hashlib.sha256(data).hexdigest()
            if not data.startswith(b'\xff\xd8'):raise ValueError('not JPEG')
            if not dst.is_file() or sha(dst)!=dig:
                temp=dst.with_suffix('.part');temp.write_bytes(data);temp.replace(dst)
            rows.append(dict(file=dst.name,bytes=p.file_size,sha256=dig))
    if len(list(raw.iterdir()))!=n:raise ValueError('extra files')
    out=root/'verified.json'
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(sha256=expected,n=n,files=rows),indent=1));tmp.replace(out)
    print(time.ctime(),site,'verified',len(rows),len({r["sha256"] for r in rows}),'unique',flush=True)
if __name__=='__main__':
    os.umask(0o077);failed=[]
    for key in sys.argv[1:] or sources:
        try:fetch(key)
        except Exception:
            import traceback
            traceback.print_exc();failed.append(key)
    if failed:sys.exit(str(failed))
