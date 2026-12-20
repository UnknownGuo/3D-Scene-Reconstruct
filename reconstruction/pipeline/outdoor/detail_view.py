"""Check native default view without a Python handler stored in the asset."""
import bpy,sys,traceback,os,subprocess,json
from pathlib import Path
path=Path(sys.argv[sys.argv.index('--')+1])
def job():
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=True)
    yield 2.5
    C=bpy.context;win=C.window_manager.windows[0]
    sp=next(a.spaces.active for a in win.screen.areas if a.type=='VIEW_3D')
    assert sp.shading.color_type=='TEXTURE' and sp.shading.type=='SOLID'
    shown=[o.name for o in C.scene.objects if o.type=='MESH' and o.visible_get()]
    assert len(shown)==1 and '精修' in shown[0]
    subprocess.run(['import','-window','root',str(path.with_suffix('.png'))],check=True)
    path.with_suffix('.ui.json').write_text(json.dumps(dict(mesh=shown[0],mode=sp.shading.color_type,projection=sp.region_3d.view_perspective),ensure_ascii=False))
    yield .18
it=job()
def tick():
    try:return next(it)
    except StopIteration:bpy.ops.wm.quit_blender()
    except Exception:
        traceback.print_exc();os._exit(1)
bpy.app.timers.register(tick,first_interval=.45,persistent=True)
