import glob
import os
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
SRC = argv[0]
OUT = argv[1]

for o in list(bpy.data.objects):
    if o.type == "MESH":
        bpy.data.objects.remove(o, do_unlink=True)

objs = sorted(glob.glob(os.path.join(SRC, "*", "*.obj")))
print("obj files", len(objs), flush=True)
for p in objs:
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=p, forward_axis="Y", up_axis="Z")
    new = [o for o in bpy.data.objects if o not in before]
    print("imported", os.path.basename(p), len(new), [len(o.data.polygons) for o in new], flush=True)

# 重链纹理
d = os.path.dirname(objs[0])
relinked = 0
for m in bpy.data.materials:
    if not m.use_nodes:
        continue
    for n in m.node_tree.nodes:
        if n.type != "TEX_IMAGE":
            continue
        img = n.image
        if img is None:
            continue
        base = os.path.basename(bpy.path.abspath(img.filepath)) if img.filepath else ""
        cand = None
        for p in glob.glob(os.path.join(SRC, "*", base)):
            cand = p
            break
        if cand is None:
            continue
        img.filepath = cand
        img.reload()
        relinked += 1
print("relinked", relinked, flush=True)

bpy.ops.wm.save_as_mainfile(filepath=OUT)
print("RAW_OK", len([o for o in bpy.data.objects if o.type == "MESH"]), "meshes")
