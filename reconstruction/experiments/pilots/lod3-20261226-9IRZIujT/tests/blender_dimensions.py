"""Independent mesh readback of part size, flags, topology and coordinates."""
from pathlib import Path
import bpy,os,json,sys,numpy as np
from collections import Counter
t=Path(os.environ['A'])
paths=[Path(q) for q in sys.argv[sys.argv.index('--')+1:]]
assert paths
for q in paths:
    objs=json.loads((q/'assembly.json').read_text())['objects']
    req={(o['id'],i):p for o in objs for i,p in enumerate(o['parts'])}
    for fname in ('Building.blend','Context.blend'):
        bpy.ops.wm.open_mainfile(filepath=str(q/fname),load_ui=False,use_scripts=False)
        bpy.context.window.view_layer=bpy.context.scene.view_layers[0]
        layer=bpy.context.view_layer
        # Blender does not evaluate transforms in excluded collections.
        # Temporarily evaluate every rejected candidate in memory, never save.
        layer.layer_collection.children['LoD3 · 未采纳 · review'].exclude=False
        layer.update()
        checked=set()
        for ob in bpy.context.scene.objects:
            if ob.type!='MESH' or 'lod3_id' not in ob:continue
            key=ob['lod3_id'],ob['part_index']
            part=req[key];assert key not in checked
            assert ob['basis']==part['basis'] and ob['role']==part['name']
            assert np.allclose(ob.matrix_world.translation,part['pos'],atol=.0002,rtol=0),(q.name,ob.name,ob.matrix_world.translation,part['pos'])
            assert np.allclose(ob.matrix_world.to_3x3(),part['rotation'],atol=.0001)
            vertices=np.asarray([v.co[:] for v in ob.data.vertices])
            assert len(vertices)==(48 if part['shape']=='cylinder' else 8)
            assert np.allclose(np.ptp(vertices,axis=0),part['size'],atol=.00001)
            edges=Counter(k for f in ob.data.polygons for k in f.edge_keys)
            assert len(edges)==len(ob.data.edges) and set(edges.values())=={2}
            checked.add(key)
        assert set(req)==checked
        print('MEASURED',q.name,fname,len(checked),flush=True)
print('OK',2*len(paths),flush=True)
