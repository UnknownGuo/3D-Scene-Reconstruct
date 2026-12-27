"""Verify real mesh buffers, layer toggles and restored local edits in a new Blender process."""
import os,runpy,json,bpy,hashlib,numpy as np
from pathlib import Path
runpy.run_path(os.path.join(os.environ['CORE'],'readback.py'),run_name='__main__')
p=json.loads(Path('plan.json').read_text());s=bpy.context.scene;b=p['refinement']
def vertices(o):
    a=np.empty((len(o.data.vertices),3),'f');o.data.vertices.foreach_get('co',a.ravel());return a
def sha(o):return hashlib.sha256(vertices(o).tobytes()).hexdigest()
signatures={o.name:sha(o)for o in s.objects if o.type=='MESH'}
l=[{o.name for o in q.objects if o.type=='MESH'}for q in s.view_layers]
if b['added']:
    assert len(l)==9 and l[8]==set(b['added']) and l[7]-l[0]==l[8]
    assert l[0]-l[7]=={k+'.'+a for k in b['substitutions']for a in ('roof','wall')}
    assert not any(l[8]&q for q in l[:7])
else:assert len(l)==7
edits={};counter=0
for k in b['modified']+b['added']:
    o=bpy.data.objects[k];m=o.data
    assert o['source']=='inferred' and m.users==1
    if k in b['added']:assert not o['em_eligible'] and o['variant']=='candidate'
    if o['role']!='roof':continue
    v=vertices(o);vg=next((g for g in o.vertex_groups if g.name.startswith(('屋段','采光'))),None)
    if vg is not None:
        ix=np.array([v.index for v in m.vertices if any(g.group==vg.index for g in v.groups)])
        name=vg.name
    else:
        # An unsubdivided plane can lack interior vertices. Select one original
        # handle for an isolated dry edit, and report the limitation explicitly.
        ix=np.array([np.argmax(v[:,2])]);name='vertex_only'
    assert len(ix)
    a=v.copy();a[ix,2]+=.075;m.vertices.foreach_set('co',a.ravel());m.update()
    assert np.array_equal(np.flatnonzero((vertices(o)!=v).any(1)),ix)
    m.vertices.foreach_set('co',v.ravel());m.update()
    assert sha(o)==signatures[k]
    edits[k]=dict(group=name,vertices=len(ix),groups=len(o.vertex_groups),restored=True)
    counter+=len(ix)
assert signatures=={o.name:sha(o)for o in s.objects if o.type=='MESH'}
out=dict(edits=edits,n_buffers=len(signatures),moved=counter,restored=True,em_candidates=0,edit_m=.075)
Path('local_edit.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('EDIT TEST',len(edits),'roof objects',counter,'vertices')
