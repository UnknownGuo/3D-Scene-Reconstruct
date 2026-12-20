"""Guest bootstrap. Only launched by isolate.run."""
import bpy, json, math, os
from mathutils import Vector, Matrix
from pathlib import Path

bpy.ops.wm.open_mainfile(filepath='/model.blend',load_ui=False,use_scripts=False)
bpy.context.preferences.filepaths.save_version=0
asset=json.loads(Path('/in/asset.json').read_text())
ns=dict(__name__='__main__',__file__='/edit.py',asset=asset,bpy=bpy,math=math,
        Vector=Vector,Matrix=Matrix,ref=bpy.data.objects['ReferenceBody'],
        inferred=bpy.data.collections['Inferred'])
exec(compile(Path('/edit.py').read_text(),'/edit.py','exec'),ns)
bpy.context.view_layer.update()
for im in bpy.data.images:
    if im.users and im.source=='FILE' and not im.packed_file:im.pack()
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath='/out/candidate.blend',compress=True,check_existing=False)
Path('/out/parts.json').write_text(json.dumps([ob.name for ob in bpy.context.scene.objects]))
