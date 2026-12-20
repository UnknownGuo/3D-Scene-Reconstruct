import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from style import *
def sequence():
 win=C.window_manager.windows[0]
 for ob in list(bpy.data.objects):bpy.data.objects.remove(ob,do_unlink=True)
 for c in list(bpy.data.collections):bpy.data.collections.remove(c)
 for i,n in enumerate(G):
  c=bpy.data.collections.new(n);C.scene.collection.children.link(c)
  c.objects.link(bpy.data.objects.new('temp.%d'%i,None))
 C.view_layer.update()
 for i,x in enumerate(['Layout','Modeling','Sculpting']):
  ws=bpy.data.workspaces[x];ws.name=MODES[i];ws.object_mode='OBJECT'
  win.workspace=ws
  yield .28
  scr=win.screen;area=next(a for a in scr.areas if a.type=='VIEW_3D')
  sp=area.spaces.active
  with C.temp_override(window=win,area=area,region=next(r for r in area.regions if r.type=='WINDOW')):
   if hidden[i]:
    sp.use_local_collections=True
    for k in sorted(hidden[i]):
     bpy.ops.object.hide_collection(collection_index=k+1,toggle=True,extend=True)
   sp.show_region_tool_header=False
   C.view_layer.update()
 win.workspace=bpy.data.workspaces[MODES[0]]
 yield .4
 check_modes();print('local switches ready',flush=True)
 C.preferences.filepaths.save_version=0
 bpy.ops.wm.save_as_mainfile(filepath=str(P/'releases/v5-01/viewport.blend'),compress=True)
seq=sequence()
def tick():
 try:return next(seq)
 except StopIteration:bpy.ops.wm.quit_blender()
 except Exception:
  import traceback;traceback.print_exc();bpy.ops.wm.quit_blender()
bpy.app.timers.register(tick,first_interval=.3,persistent=True)
