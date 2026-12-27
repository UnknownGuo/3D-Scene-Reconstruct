"""Read saved layers/geometry using the baseline verifier, then dry-edit a named region in memory."""
import os,runpy,bpy,hashlib,numpy as np,json
from pathlib import Path
runpy.run_path(os.path.join(os.environ['CORE'],'readback.py'),run_name='__main__')
p=json.loads(Path('plan.json').read_text());s=bpy.context.scene;k=p['focus']
obj=bpy.data.objects[k+'.roof'];m=obj.data
def buf(mesh):
    v=np.empty(len(mesh.vertices)*3,'f');mesh.vertices.foreach_get('co',v)
    return v.reshape(-1,3)
def signature(o):
    return hashlib.sha256(buf(o.data).tobytes()).hexdigest()
other={o.name:signature(o) for o in s.objects if o.type=='MESH' and o.name!=obj.name}
before=buf(m)
vg=next((g for g in obj.vertex_groups if g.name.startswith('采光')),None) or next((g for g in obj.vertex_groups if g.name.startswith('屋段')),None)
assert vg is not None
idx=np.array([v.index for v in m.vertices if any(g.group==vg.index for g in v.groups)])
assert len(idx)>0
edited=before.copy();edited[idx,2]+=.075
m.vertices.foreach_set('co',edited.ravel());m.update();bpy.context.view_layer.update()
after=buf(m)
assert np.array_equal(np.where((before!=after).any(axis=1))[0],idx)
assert all(signature(bpy.data.objects[n])==t for n,t in other.items())
m.vertices.foreach_set('co',before.ravel());m.update()
assert np.array_equal(before,buf(m))
alt=p['numbers'].get('boundary_candidate')==k
cand=[o for o in s.objects if o.name.startswith(k+'.hypothesis.') or o.name.startswith(k+'.outline.')]
for o in cand:
    assert o['source']=='inferred' and not o['em_eligible']
    assert [i for i,v in enumerate(s.view_layers,1) if o.name in v.objects]==[8,9]
if cand:
    v1={o.name for o in s.view_layers[0].objects};v8={o.name for o in s.view_layers[7].objects}
    assert v8-v1=={o.name for o in cand}
    assert v1-v8==({k+'.wall',k+'.roof'} if alt else set())
    assert {o.name for o in s.view_layers[8].objects if o.type=='MESH'}=={o.name for o in cand}
report=dict(subject=k,group=vg.name,edit_m=.075,vertices_moved=len(idx),outside_vertices_changed=0,
    other_objects_unchanged=len(other),restored=True,candidate_objects=[o.name for o in cand],em_candidates=0,mesh_groups=len(obj.vertex_groups))
Path('local_edit.json').write_text(json.dumps(report,ensure_ascii=False,indent=1));print('LOCAL_EDIT',report)
