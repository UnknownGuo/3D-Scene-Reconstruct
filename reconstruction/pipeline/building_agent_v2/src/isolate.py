"""Only this runner executes Blender, including file reopens and review renders."""
import os,resource,subprocess,shutil,tempfile,signal,time,sys,json,stat,hashlib,re
from pathlib import Path
HOME=Path(__file__).resolve().parents[1]
BL=Path(os.environ.get("BL") or os.environ.get("RECON_BLENDER") or shutil.which("blender") or "blender").resolve()
def write(p,v):
    p=Path(p);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2))
    os.replace(q,p)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def strict(p):
    return p.exists() and stat.S_ISREG(p.lstat().st_mode) and p.stat().st_nlink==1
def run(tool,inp,out,argv,*,model=None,stage=None,photos=None,source=None,timeout=115):
    # A disposable mount namespace has only the explicit inputs. No host home, session
    # bus, GPU, sockets, inference keys or inherited descriptors. Never run unsandboxed.
    assert tool in ('scene','render','execute','probe')
    out.mkdir(parents=True,exist_ok=True)
    scratch=Path('/run/user')/str(os.getuid())
    with tempfile.TemporaryDirectory(prefix='bl-run-',dir=scratch) as tmp:
        work=Path(tmp)
        cmd=['/usr/bin/bwrap','--unshare-all','--unshare-user','--disable-userns','--die-with-parent','--new-session','--cap-drop','ALL',
             '--clearenv','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64',
             '--symlink','usr/bin','/bin','--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache',
             '--ro-bind','/etc/fonts','/etc/fonts','--dev','/dev','--proc','/proc','--tmpfs','/tmp','--dir','/tmp/home',
             '--ro-bind',str(BL.parent),'/blender','--ro-bind',str(HOME/'src'/(tool+'.py')),'/tool.py',
             '--ro-bind',str(inp.resolve()),'/in','--bind',tmp,'/out','--chdir','/out']
        for k,v in [('HOME','/tmp/home'),('TMPDIR','/tmp'),('PATH','/usr/bin'),('LANG','C.UTF-8'),
                    ('OPENBLAS_NUM_THREADS','1'),('OMP_NUM_THREADS','1'),('PYTHONDONTWRITEBYTECODE','1')]:
            cmd+=['--setenv',k,v]
        for path,target in [(model,'/model.blend'),(stage,'/scene.blend'),(photos,'/photos'),(source,'/edit.py')]:
            if path:cmd+=['--ro-bind',str(path.resolve()),target]
        cmd+=['/usr/bin/prlimit','--core=0','--nofile=1024','--fsize=268435456','--as=12884901888','--cpu='+str(timeout*3),
              '--','/blender/blender','--background','--factory-startup','--offline-mode','-noaudio','-t','3','-Y',
              '--python-exit-code','11','-P','/tool.py','--',*argv]
        started=time.monotonic()
        with tempfile.TemporaryFile() as log:
            proc=subprocess.Popen(cmd,env={'PATH':'/usr/bin:/bin','LANG':'C.UTF-8'},start_new_session=True,
                                  stdin=subprocess.DEVNULL,stdout=log,stderr=log,close_fds=True)
            reason=''
            try:
                while proc.poll() is None:
                    if time.monotonic()-started>timeout:reason='timeout'
                    elif os.fstat(log.fileno()).st_size>8*1024**2:reason='excessive log'
                    elif sum(x.lstat().st_size for x in work.iterdir() if not x.is_symlink())>480*1024**2:reason='oversize output'
                    if reason:break
                    time.sleep(.12)
            finally:
                if proc.poll() is None:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                proc.wait()
            log.seek(max(0,os.fstat(log.fileno()).st_size-60000));tail=log.read().decode('utf8','replace')
        elapsed=round(time.monotonic()-started,3)
        label=tool+('_'+argv[0] if tool=='scene' else '')
        (out/(label+'.log')).write_text(tail)
        write(out/(label+'.receipt.json'),dict(seconds=elapsed,code=proc.returncode,reason=reason,process='bwrap'))
        if reason or proc.returncode!=0:
            lines=tail.splitlines()
            marks=[i for i,l in enumerate(lines) if l.startswith('Traceback (most recent call last)')]
            message='\n'.join(lines[marks[-1]:marks[-1]+14])[:1600] if marks else tail[-1540:]
            raise RuntimeError(f'{label} failed {reason} ({proc.returncode})\n'+message)
        names={'execute':['candidate.blend','parts.json'],'scene':['base.blend','audit.json','assembly.json','Context.blend','init.json'],
               'render':['render.json','render.png'],'probe':['probe.json']}[tool]
        for f in names:
            src=work/f
            if not strict(src):continue
            dest=out/f
            if dest.exists():raise RuntimeError('immutable output conflict: '+f)
            scratch=out/('.copy-'+f)
            shutil.copyfile(src,scratch);scratch.replace(dest)
        return tail[-2000:]
