"""Compare transformed Blender meshes of each old model and its presentation control."""
from pathlib import Path
import sys,json,bpy,hashlib,numpy as np
from collections import Counter
P=Path(__file__).resolve().parents[2]
def read(path):
 bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=True);bpy.context.view_layer.update()
 a=Counter()
 for ob in bpy.context.scene.objects:
  if ob.type!='MESH':continue
  me=ob.data
  v=np.empty((len(me.vertices),3),'f');me.vertices.foreach_get('co',v.ravel())
  l=np.empty(len(me.loops),'i');me.loops.foreach_get('vertex_index',l)
  q=np.empty(len(me.polygons),'i');me.polygons.foreach_get('loop_start',q)
  a[hashlib.sha256(np.array(ob.matrix_world).tobytes()+v.tobytes()+l.tobytes()+q.tobytes()).hexdigest()]+=1
 return a
for s in ['b_block','village_farm','reservoir']:
 root=P/'runs'/s;out=root/'v5-01'
 a=read(root/'rc5-dev/legacy_masks/UNACCEPTED.blend');b=read(out/'display.blend')
 print(s,sum(a.values()),sum(b.values()),a==b);assert a==b and len(a)
 (out/'control.json').write_text(json.dumps(dict(meshes=sum(a.values()),identical=True)))
