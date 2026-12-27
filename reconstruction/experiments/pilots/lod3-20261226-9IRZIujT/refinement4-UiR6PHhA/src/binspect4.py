import bpy,sys,os
from pathlib import Path
B=bpy.data;C=bpy.context;f=Path(os.environ['L'])/'batch'
for site,bid in (('b_block','B004'),('industrial','B048'),('plymouth','B013')):
    bpy.ops.wm.open_mainfile(filepath=str(f/site/'model.blend'),load_ui=False,use_scripts=False)
    print(site,len(B.objects),[p.name for p in B.scenes],len(C.scene.objects),[vl.name for vl in C.scene.view_layers],len([o for o in C.scene.objects if o.visible_get()]))
    for sub in ['.wall','.roof']:
        o=B.objects[bid+sub]
        print(o.name, o.parent and o.parent.name, o.type,o.visible_get(),o.hide_viewport,o.hide_get(),list(o.location),len(o.data.materials), sorted(set(p.material_index for p in o.data.polygons)),len(o.data.polygons),len(o.data.vertices),len(o.modifiers),list(o.keys())[:6])
        if sub=='.roof':print([m.name for m in o.data.materials][:25])
