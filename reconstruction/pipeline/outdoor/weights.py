"""Pinned offline multimodal building reviewer. No external inference."""
from fetch import get,sha,here
from pathlib import Path
import os,json,time,hashlib,concurrent.futures as futures
repo="Qwen/Qwen3-VL-4B-Instruct"
rev="ebb281ec70b05090aa6165b016eac8ec08e71b17"
root=here/'models'/repo.split('/')[1]
allowed={'model-00001-of-00002.safetensors':'30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9','model-00002-of-00002.safetensors':'046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6'}
def task(p):
    name=p['rfilename'];size=p['size']
    if name not in allowed and not name.endswith(('.json','.txt','.md')):return
    assert Path(name).name==name
    dest=root/name;url='https://huggingface.co/'+repo+'/resolve/'+rev+'/'+name
    if name in allowed:
        expected=allowed[name]
        assert p['lfs']['sha256']==expected
        if not dest.exists():
            tmp=dest.with_suffix('.part');done=root/(name+'.progress');done.mkdir(exist_ok=True)
            fd=os.open(tmp,os.O_CREAT|os.O_RDWR,0o600);os.ftruncate(fd,size)
            def copy(a):
                b=min(size,a+32*1024**2)-1;tag=done/str(a)
                if tag.is_file() and hashlib.sha256(os.pread(fd,b-a+1,a)).hexdigest()==tag.read_text():return
                for retry in range(10):
                    try:
                        with get(url,(a,b)) as r: data=r.read(b-a+1)
                        assert len(data)==b-a+1 and os.pwrite(fd,data,a)==len(data)
                        tag.write_text(hashlib.sha256(data).hexdigest())
                        if a%(256*1024**2)==0:print(time.ctime(),name,a,'/',size,flush=True)
                        return
                    except Exception as e:
                        print(a,repr(e)[:130],flush=True)
                        if retry==9:raise
                        time.sleep(min(2**retry,45))
            with futures.ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(copy,range(0,size,32*1024**2)))
            os.fsync(fd);os.close(fd)
            if sha(tmp)!=expected:raise ValueError('incorrect weights')
            tmp.replace(dest)
        assert sha(dest)==expected
    else:
        assert size<16*1024**2
        if not dest.is_file():
            with get(url) as r:data=r.read(size+10)
            assert len(data)==size
            dest.write_bytes(data)
        assert dest.stat().st_size==size
    return (name,sha(dest))
if __name__=='__main__':
    os.umask(0o077);root.mkdir(parents=True,exist_ok=True)
    with get('https://huggingface.co/api/models/'+repo+'/revision/'+rev+'?blobs=true') as r: index=json.load(r)
    assert index['sha']==rev
    dig=dict(t for p in sorted(index['siblings'],key=lambda r:r['size']) if (t:=task(p)))
    assert set(allowed)<=set(dig)
    (root/'PINNED.json').write_text(json.dumps({'repo':repo,'revision':rev,'digests':dig},indent=1))
    print(time.ctime(),'weights verified',len(dig))
