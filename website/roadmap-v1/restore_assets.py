import hashlib,pathlib,subprocess,concurrent.futures
from pathlib import Path
def load(line):
 sha,name=line.split()
 f=Path(name)
 if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest()==sha:return
 assert f.parts[0]=='assets' and '..' not in f.parts
 data=subprocess.check_output(['curl','-fsSL','--max-time','22','--retry','2','https://3d.mingqiguo.com/'+str(f.relative_to('assets'))])
 if hashlib.sha256(data).hexdigest()!=sha:raise ValueError(name)
 f.write_bytes(data)
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as workers:list(workers.map(load,Path('webassets.sha256').read_text().splitlines()))
print('assets verified')
