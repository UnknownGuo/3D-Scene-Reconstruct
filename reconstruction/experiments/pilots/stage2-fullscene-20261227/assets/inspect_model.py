import bpy
from collections import Counter
print("COLLECTIONS", [(c.name,len(c.objects),c.hide_render,c.hide_viewport) for c in bpy.data.collections])
for o in bpy.context.scene.objects:
 if o.type=='MESH':
  print(o.name, len(o.data.vertices), len(o.data.polygons), o.hide_render, o.hide_viewport, [c.name for c in o.users_collection], [m.name if m else '-' for m in o.data.materials], [m.type for m in o.modifiers], [tuple(round(e,4) for e in v) for v in o.bound_box][::6])
for m in bpy.data.materials:
 if m.node_tree:
  print("MAT",m.name, [(x.type, x.image.name if x.type=="TEX_IMAGE" and x.image else "") for x in m.node_tree.nodes], m.surface_render_method)
