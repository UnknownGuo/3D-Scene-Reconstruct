"""Actual workspace switching with saved UI loaded, scripts disabled."""
import sys,traceback,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from style import *
def sequence():
 for file in sys.argv[sys.argv.index('--')+1:]:
  path=P/file;print('OPEN',path,flush=True)
  bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=True)
  yield 1.
  win=C.window_manager.windows[0]
  assert win.workspace.name==MODES[0]
  row={}
  for i in [0,1,2,0]:
   win.workspace=bpy.data.workspaces[MODES[i]]
   yield .8
   assert win.workspace.name==MODES[i]
   sp=next(a.spaces.active for a in win.screen.areas if a.type=='VIEW_3D')
   check_modes()
   row[i]=dict(name=win.workspace.name,visible=sum(ob.visible_get(view_layer=win.view_layer,viewport=sp) for ob in C.scene.objects),shading=sp.shading.color_type,ortho=sp.region_3d.view_perspective)
   ar=next(a for a in win.screen.areas if a.type=='VIEW_3D')
   region=next(r for r in ar.regions if r.type=='WINDOW')
   row[i].update(projection=[list(r) for r in sp.region_3d.perspective_matrix],size=[region.width,region.height])
   print(win.workspace.name,row[i]['visible'],flush=True)
   subprocess.run(['import','-window','root',str(path.with_name(path.stem+str(i)+'.png'))],check=True)
  path.with_suffix('.ui.json').write_text(json.dumps(row,ensure_ascii=False))
seq=sequence()
def tick():
 try:return next(seq)
 except StopIteration:bpy.ops.wm.quit_blender()
 except Exception:
  traceback.print_exc();os._exit(1)
bpy.app.timers.register(tick,first_interval=.3,persistent=True)
