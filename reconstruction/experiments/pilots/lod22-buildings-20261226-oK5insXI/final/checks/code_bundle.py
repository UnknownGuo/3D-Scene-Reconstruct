#!/usr/bin/env python3
"""Bundle the internal code and regression tests only. No source imagery or upstream outputs."""
import tarfile,gzip,hashlib,io
from pathlib import Path
root=Path(__file__).resolve().parents[1]
source=[root/'README.md',*root.glob('*.sh'),*(root/'config').glob('*.json'),*(root/'src').glob('*.py'),*(root/'src').glob('*.cpp'),*(root/'publish').glob('*.py'),*(root/'publish').glob('*.css'),*(root/'publish').glob('*.js')]
source.extend(root/'checks'/k for k in ['test_boundaries.py','compare_previous.py','code_bundle.py'])
paths=sorted(set(source))
def sha(b):return hashlib.sha256(b).hexdigest()
entries={}
for f in paths:
    assert f.is_file()and not f.is_symlink()and f.stat().st_size<200000 and f.suffix in {'.sh','.md','.py','.cpp','.js','.css','.json'}
    entries[f.relative_to(root).as_posix()]=f.read_bytes()
signature=''.join(sha(b)+'  '+s+'\n'for s,b in entries.items())
entries['source.sha256']=signature.encode()
stream=io.BytesIO()
with gzip.GzipFile(fileobj=stream,mode='wb',mtime=0)as gz:
    with tarfile.open(mode='w',fileobj=gz)as arc:
        for s,b in entries.items():
            inf=tarfile.TarInfo('lod22/'+s)
            inf.mode=0o700 if s.endswith('.sh')else 0o600
            inf.size=len(b);arc.addfile(inf,io.BytesIO(b))
out=root/'checks/lod22-source.tar.gz'
if out.exists():assert out.read_bytes()==stream.getvalue(),'a different signed bundle exists'
else:out.write_bytes(stream.getvalue())
with tarfile.open(out,mode='r:gz')as arc:
    assert all(f.isfile()and f.name.startswith('lod22/') for f in arc)
    assert {q.name[6:]:arc.extractfile(q).read()for q in arc}==entries
out.with_suffix('.sha256').write_text(sha(out.read_bytes())+'  '+out.name+'\n')
print('SOURCE_ONLY',len(entries)-1,len(stream.getvalue()),sha(out.read_bytes()))
