from core import *
import shutil
from pathlib import Path
X=Path(__file__).resolve().parents[1];P=X/'private';r=P/'registered12';used={a['key']for a in load(P/'wall12_original/registry.json')};rows=[]
for tag in ['joint_view','detail8']:
 for row in load(P/tag/'registry.json'):
  k=row['key'];src=P/tag/'photo'/(k+'.png');assert sha(src)==row['photo_sha'];
  if k not in used:rows.append(row)
assert len(rows)==42 and len(set(a['key']for a in rows)|used)==47;assert {t['site']for t in rows}==set(sites);r.mkdir(exist_ok=False);(r/'photo').mkdir();save(r/'registry.json',rows)
for row in rows:
 k=row['key'];f=X/'delivery/view10c/views/photo'/(k+'.png');assert sha(f)==row['photo_sha'];shutil.copyfile(f,r/'photo'/f.name)
print('RERENDER',len(rows))
