"""Read-only D5 Blender tests (all changes in memory)."""
from pathlib import Path as P
import bpy, numpy as np, json, runpy
from mathutils import Vector
L=P(__file__).resolve().parent
api=runpy.run_path(str(L/'apply.py'))
s='b_block'
bpy.ops.wm.open_mainfile(filepath=str(P('assembled_d5',s,'model.blend').resolve()),load_ui=False)
assert 'World' in api, 'missing evaluated terrain/occlusion test'
w=api['World'](s)
assert w.ground(np.array([186.533,206.099]))['asphalt']
assert not w.ground(np.array([186.533,200.099]))['asphalt']
car=bpy.data.objects['V001']; v=np.array(car.matrix_world @ Vector(tuple(np.mean(car.bound_box,axis=0))))
b=w.blocker(v+[0,0,4],v-[0,0,1],None)
assert b=='V001', b
print('ground and blocker PASS',flush=True)

assert 'apply' in api, 'Blender integration absent'
pre={o.name: np.array(o.matrix_basis) for o in bpy.data.objects}
result=api['apply'](s)
json.dumps(result,allow_nan=False)
assert (result['lamps'],result['poles'])==(3,0)
assert result['changed']>=1,result
for e in result['records']:
    o=bpy.data.objects[e['id']];ev=bpy.data.objects['EV_'+e['id']]
    assert o.data==ev.data and o.matrix_basis==ev.matrix_basis
    assert e['classification']['winner']=='lamp' and not e['classification']['changed']
    if e['changed']:
        assert e['rays'][0]['clear'] and e['rays'][0]['asphalt']
        assert sum(a['clear'] for a in e['rays'])>=4
        assert e['rays'][0].get('ground_source') in ('observed','inferred'), 'placeholder not eligible'
        assert e['before']['native_aim']==None and e['after']['direction_source']=='inferred'
        assert e['after']['error_deg']<2
        assert 'r3_lamp' in o and o['r3_lamp']==ev['r3_lamp']
for o in bpy.data.objects:
    np.testing.assert_array_equal(o.matrix_basis,pre[o.name])
print('D5 b_block PASS',[(e['id'],e['reason']) for e in result['records']])

for e in result['records']:
    if not e['changed']:continue
    # With both arms extended along the sightline the near ray was self-blocked.
    assert abs(np.dot(e['after']['bar'],e['road']['tangent']))>.999, 'bar must cross the aim ray'
    for q in e['rays']:
        if q['clear']:
            assert w.blocker(np.array(e['test_origin']),np.array(q['xyz'])+[0.,0.,.07],e['id'])==None
print('edited ray recast PASS')
