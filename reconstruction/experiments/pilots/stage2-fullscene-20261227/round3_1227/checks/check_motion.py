import bpy,numpy as np,hashlib,json,sys
from pathlib import Path
s=bpy.context.scene;R=Path(__file__).resolve().parents[1];site=s['site'];o=next(a for a in s.view_layers[0].objects if a.get('stable_id')=='Terrain');m=o.data;d=R/'motion'/site
assert s.get('display_inferred_surface')=='R3','needs R3 continuous surface'
assert s.get('rt_manifest','')=='' and not s.get('radio_hash'),'do not imply edited display has matched RT'
t=np.load(d/'interp.npz');v=np.empty(len(m.vertices)*3,'f4');m.vertices.foreach_get('co',v);v=v.reshape(-1,3)+np.asarray(o.location,dtype='f4');assert np.array_equal(v,t['v']),'terrain not bound'
f=np.empty(len(m.loops),'i4');m.loops.foreach_get('vertex_index',f);assert hashlib.sha256(f.tobytes()).hexdigest()==str(t['faces']);i=np.empty(len(m.polygons),'i4');m.attributes['source_code'].data.foreach_get('value',i);assert not np.any(t['moved']&(i==0))
assert len({q.data.as_pointer() for q in s.objects if q.get('stable_id')=='Terrain'})==1
attrs=np.empty(len(m.polygons),'?');m.attributes['inferred_surface'].data.foreach_get('value',attrs);assert np.array_equal(attrs,t['moved'])
image=bpy.data.images['SURFACE_R3'];assert image.packed_file and hashlib.sha256(image.packed_file.data).hexdigest()==hashlib.sha256((d/'field.png').read_bytes()).hexdigest();assert image.size[0]>0
bound=[n for mat in m.materials for n in mat.node_tree.nodes if n.type=='TEX_IMAGE' and n.image==image and n.outputs[0].is_linked];assert bound
print('PASS-GROUND-READBACK',site,len(f)//3,int(attrs.sum()),len(bound),image.size[:],flush=True)

assert s['surface_sha256']==hashlib.sha256((d/'interp.npz').read_bytes()).hexdigest()
idx=np.empty(len(m.polygons),'i4');m.polygons.foreach_get('material_index',idx);assert np.array_equal(np.array(m['evidence_slots'])[idx],i)
assert [k.material.name.split(' · ')[-1] for k in s.objects['EV_Terrain'].material_slots]==[['observed','inferred','placeholder','unknown'][j]for j in m['evidence_slots']]
print('EVIDENCE-SLOTS',site,len(m['evidence_slots']))