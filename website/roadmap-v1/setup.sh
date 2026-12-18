set -eu
umask 077
cd ~/data3/3D-Reconstruction/website/roadmap-v1
tar xzf source.tgz
mkdir -p assets/figures
cat > restore_assets.py <<'PY'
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
PY
python3 restore_assets.py
python3 build_atlas.py --check
python3 maintenance/verify_release.py
echo DONE
