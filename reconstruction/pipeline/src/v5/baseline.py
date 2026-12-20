"""Only presentation changes. No recomputing RC5 geometry or moving objects."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from style import *
for s in ('b_block','village_farm','reservoir'):
 bpy.ops.wm.open_mainfile(filepath=str(P/'releases/v5-01/viewport.blend'),load_ui=True)
 for ob in list(C.scene.objects):bpy.data.objects.remove(ob,do_unlink=True)
 mp=mat();p=P/'runs'/s;root=p/'rc5-dev/legacy_masks'
 with bpy.data.libraries.load(str(root/'UNACCEPTED.blend'),link=False) as (fr,to):to.objects=fr.objects
 j=json.loads((root/'objects.json').read_text());rev={i['id'] for i in j['objects'] if i['review']}
 for ob in to.objects:
  k=ob['cls'];src=ob['source'];key=ob['entity']
  idx={'building':0,'vehicle':1,'tree':2,'trunk':2,'terrain':3 if src=='observed' else 4,'vegetation':5,'water':6}[k]
  if src=='placeholder':idx=8 if k=='water' else 7
  if key in rev:idx=9
  ob.color=evidence(idx)
  ob.data.materials.clear();ob.data.materials.append(mp[{'building':1,'vehicle':7,'tree':3,'trunk':3,'terrain':2,'water':6,'vegetation':4}[k]])
  bpy.data.collections[G[idx]].objects.link(ob)
 C.scene['status']='RC5 presentation control only';C.scene['site']=s
 write(p/'v5-01/display.blend')
 print(s,len(C.scene.objects))
