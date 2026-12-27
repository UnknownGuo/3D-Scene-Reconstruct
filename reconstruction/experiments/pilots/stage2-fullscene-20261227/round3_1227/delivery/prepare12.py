from pathlib import Path
import sys,json,hashlib,shutil
X=Path(__file__).resolve().parents[1];D=X/'delivery';k=sys.argv[1];o=D/k;src=D/'dossier10';p=D/'dossier10.payload';data=json.loads(p.read_text());assert not o.exists() and not (D/(k+'.payload')).exists();assert len(data['cases'])==47;o.mkdir();(o/'blender').mkdir();(o/'views/after').mkdir(parents=True)
for tag in ['photo','before']:shutil.copytree(src/'views'/tag,o/'views'/tag)
for s,z in data['sites'].items():shutil.copyfile(X/'native11'/s/'model.blend',o/z['file'])
for t in data['cases']:
 f=t['k']+'.png';d='wall12_original' if 'exp' in t else 'registered12';shutil.copyfile(X/'private'/d/'model'/f,o/'views/after'/f)
shutil.copyfile(p,D/(k+'.payload'));print('STAGED',len(list(o.rglob('*.png'))),len(list(o.rglob('*.blend'))))
