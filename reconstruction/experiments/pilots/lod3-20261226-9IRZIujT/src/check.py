"""Read two Blender files in a fresh process, independently verify baseline and each part."""
import bpy,sys,os,json,hashlib
import numpy as np
from pathlib import Path
root=Path(sys.argv[-1]).resolve()
read=lambda n:json.loads((root/n).read_text())
meta=read('source.json');spec=read('assembly.json');bid=meta['bid'];C=bpy.context
def load(p):
    bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
    C.window.view_layer=C.scene.view_layers[0];C.view_layer.update()
def digest(o):
    h=hashlib.sha256(np.asarray(o.matrix_world,dtype='<f4').round(5).tobytes())
    if o.type=='MESH':
        for col,field,dt,n in ((o.data.vertices,'co','f',3),(o.data.loops,'vertex_index','i',1),(o.data.polygons,'material_index','i',1)):
            buf=np.empty(len(col)*n,dt);col.foreach_get(field,buf);h.update(buf.tobytes())
    return h.hexdigest()
def visible():return {o.name for o in C.view_layer.objects if o.type=='MESH' and o.visible_get()}
path=Path(os.environ['L'])/'batch'/meta['site']/'model.blend'
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(path)==meta['blend']
load(path);orig={o.name:digest(o) for o in C.scene.objects if o.type=='MESH'};before=visible()
docs={}
for name in ('Context.blend','Building.blend'):
    load(root/name);sc=C.scene
    sel=orig if name=='Context.blend' else {k:orig[k] for k in [bid+'.wall',bid+'.roof']}
    for k,v in sel.items():assert digest(sc.objects[k])==v,k
    expect=before if name=='Context.blend' else set(sel)
    active={o['id'] for o in spec['objects']if o['active']}
    groups={o['id']:o for o in spec['objects']}
    seen=set();enabled=visible();addition=set()
    for ob in sc.objects:
        if 'lod3_id' not in ob or ob.type!='MESH':continue
        id=ob['lod3_id'];idx=ob['part_index']
        assert id in groups and ob.parent['lod3_id']==id and ob['source']=='inferred' and not ob['em_eligible']
        assert (id,idx) not in seen;seen.add((id,idx))
        assert (ob.name in enabled)==(id in active),(name,id,idx)
        if id in active:
            addition.add(ob.name)
            part=groups[id]['parts'][idx]
            assert np.allclose(np.array(ob.matrix_world.translation),part['pos'],atol=.0002,rtol=0)
            assert np.allclose(np.array(ob.matrix_world.to_3x3()),part['rotation'],atol=.0001)
            assert ob.data.users==1 and not ob.data.validate()
            assert np.allclose(np.ptp(np.asarray([v.co[:]for v in ob.data.vertices]),axis=0),part['size'],atol=.00001)
            assert ob['basis']==part['basis'] and ob['role']==part['name']
    assert len(seen)==sum(len(o['parts']) for o in groups.values())
    assert enabled==expect|addition,(name,len(enabled),len(expect),len(addition),list(expect-enabled)[:5])
    lc=C.view_layer.layer_collection.children['LoD3 · 推断构件 · inferred']
    lc.exclude=True;C.view_layer.update();assert visible()==expect
    lc.exclude=False;C.view_layer.update();assert visible()==enabled
    for layer in list(sc.view_layers)[1:]:
        assert not any('lod3_id' in o for o in layer.objects)
    docs[name]=dict(sha=sha(root/name),unchanged=len(sel),before_visible=len(expect),additional_visible=len(addition),verified_objects=len(seen),toggle=True,external_layers_unchanged=True)
    print(name,docs[name],flush=True)
(root/'verified.json').write_text(json.dumps(docs,indent=2))
