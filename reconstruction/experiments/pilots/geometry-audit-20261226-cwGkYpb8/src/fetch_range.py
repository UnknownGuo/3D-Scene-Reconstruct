"""Bounded, restartable HTTPS retrieval for public, checksummed archives."""
import hashlib,concurrent.futures,subprocess,sys,os,time,re,json,zipfile,shutil
from pathlib import Path
def fetch(url,path,length,check,nworker=3,partsize=4*1024**2):
    assert url.startswith('https://') and re.fullmatch('[a-f0-9]{32}',check)
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        with path.open('rb')as f:assert hashlib.file_digest(f,'md5').hexdigest()==check
        return
    parts=path.with_name(path.name+'.pieces');parts.mkdir(exist_ok=True)
    binding=json.dumps(dict(url=url,length=length,md5=check,partsize=partsize),indent=1)
    info=parts/'source.json'
    if info.is_file():assert info.read_text()==binding
    else:info.write_text(binding)
    def one(t):
        a,b=t;f=parts/('%012d.bin'%a);tmp=f.with_suffix('.pending');head=f.with_suffix('.headers')
        if f.exists()and f.stat().st_size==b-a+1:return f
        for i in range(12):
            offset=a+(tmp.stat().st_size if tmp.is_file()else 0)
            if offset>b:tmp.unlink();offset=a
            frag=tmp.with_suffix('.fragment')
            ret=subprocess.run(['curl','-4','-fsSL','--connect-timeout','16','--max-time','330','--max-filesize',str(b-offset+1),'-D',str(head),'-r',str(offset)+'-'+str(b),'-o',str(frag),url],capture_output=True)
            h=head.read_text(errors='replace')if head.exists()else ''
            good=re.search(r'(?mi)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)',h)
            if good and tuple(map(int,good.groups()))==(offset,b,length)and frag.is_file()and 0<frag.stat().st_size<=b-offset+1:
                with tmp.open('ab')as out,frag.open('rb')as src:shutil.copyfileobj(src,out)
                frag.unlink()
                if tmp.stat().st_size==b-a+1:
                    tmp.replace(f);print(time.strftime('%T'),a,b,'ready',flush=True);return f
            print('retry',i,offset,ret.returncode,ret.stderr.decode(errors='replace')[-120:],flush=True)
            if '429 Too Many' in h:time.sleep(90)
            else:time.sleep(min(40,4*(i+1)))
        raise RuntimeError((a,b,'range failed'))
    tasks=[(a,min(length-1,a+partsize-1))for a in range(0,length,partsize)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=nworker)as pool:
        from concurrent.futures import as_completed
        pending={pool.submit(one,p):p for p in tasks}
        done={};failed=[]
        for f in as_completed(pending):
            try:done[pending[f]]=f.result()
            except Exception as ex:failed.append(str(ex));print('failed',ex,flush=True)
        if failed:raise RuntimeError(failed)
        files=[done[p]for p in tasks]
    assembled=path.with_suffix('.joining')
    with assembled.open('wb')as out:
        for f in files:
            with f.open('rb')as inp:shutil.copyfileobj(inp,out)
    with assembled.open('rb')as f:assert assembled.stat().st_size==length and hashlib.file_digest(f,'md5').hexdigest()==check
    with zipfile.ZipFile(assembled)as z:assert z.testzip()is None
    assembled.rename(path)
    print('DOWNLOAD_VERIFIED',path,length,check,flush=True)
if __name__=='__main__':fetch(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],int(sys.argv[5]),int(sys.argv[6]))
