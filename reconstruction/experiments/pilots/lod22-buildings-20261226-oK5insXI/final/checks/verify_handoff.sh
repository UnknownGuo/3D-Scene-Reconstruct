#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd -P)/runtime.sh"
(
cd handoff
sha256sum -c lod22-scenes.zip.sha256
)
"$V" - <<'PY'
from pathlib import Path
import tempfile, subprocess,zipfile,os
with tempfile.TemporaryDirectory(prefix='pack-',dir=Path.cwd()/'checks') as td:
    with zipfile.ZipFile('handoff/lod22-scenes.zip')as z:
        assert all(p.startswith('lod22-scenes/') and '..' not in p for p in z.namelist())
        z.extractall(td)
    wd=Path(td)/'lod22-scenes'
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=wd,check=True)
    print('UNPACKED',len((wd/'SHA256SUMS').read_text().splitlines()),flush=True)
    (Path(td)/'reopen.py').write_text('''
import bpy,json
from pathlib import Path
p=Path.cwd()
out={}
for path in sorted((p/'batch').glob('*/*.blend')):
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    s=path.parent.name
    v=json.loads((path.parent/'review_view.json').read_text())
    images=[im for im in bpy.data.images if im.filepath and not im.packed_file and im.source in ('FILE','MOVIE','SEQUENCE','TILED')]
    assert not images and not bpy.data.libraries, (s,images)
    n=len(bpy.context.scene.view_layers)
    if path.name=='review.blend':
        assert n==10 and v['same_first_nine']
    else:assert n==len(json.loads((path.parent/'readlayers.json').read_text()))
    out[str(path.relative_to(p))]=[len(bpy.data.objects),n,len(images)]
    print('PORTABLE_BLENDER',s,path.name,out[str(path.relative_to(p))],flush=True)
assert len(out)==10
(p.parent/'open.json').write_text(json.dumps(out))
''')
    subprocess.run([os.environ['BLENDER'],'--background','--factory-startup','--disable-autoexec','--python-exit-code','1','--python',str(Path(td)/'reopen.py')],cwd=wd,check=True)
    subprocess.run([os.environ['SIONNA_PY'],'-c','''
import json, gc
from pathlib import Path
import mitsuba as mi
mi.set_variant("llvm_ad_mono_polarized")
from sionna import rt
p=Path.cwd()
counts={}
for site,x in json.loads(Path('result.json').read_text())['scenes'].items():
    s=rt.load_scene(f'batch/{site}/rt/scene.xml',merge_shapes=False)
    assert len(s.objects)==x['rt']['objects']
    print('PORTABLE_RT',site,len(s.objects),flush=True)
    counts[site]=len(s.objects)
    del s
    gc.collect()
assert len(counts)==6 and sum(counts.values())==1464
(p.parent/'counts.json').write_text(json.dumps(counts))
'''],cwd=wd,check=True)
    import json,hashlib
    q=dict(archive=hashlib.sha256(Path('handoff/lod22-scenes.zip').read_bytes()).hexdigest(),open_blend=json.loads((Path(td)/'open.json').read_text()),rt=json.loads((Path(td)/'counts.json').read_text()))
    Path('checks/handoff.json').write_text(json.dumps(q,indent=2))
print('UNPACKED_CHECKS_OK')
PY
