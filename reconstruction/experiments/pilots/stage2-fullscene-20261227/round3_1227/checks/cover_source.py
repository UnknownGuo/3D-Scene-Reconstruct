import bpy,sys,json,hashlib,numpy as np
from pathlib import Path
s=bpy.context.scene;site=s['site'];o=s.view_layers[0].objects['Terrain'];m=o.data;e=s.objects['EV_Terrain'];X=Path(__file__).resolve().parents[1];q=np.load(X/s['display_source']/site/'interp.npz');assert e.data==m
index=np.empty(len(m.polygons),'i4');m.polygons.foreach_get('material_index',index);code=np.empty_like(index);m.attributes['source_code'].data.foreach_get('value',code);tex=np.array([bool(t.get('inferred_colour'))for t in m.materials])[index]
print('UNBOUND',site,int((tex&(code==0)).sum()),int((tex&q['vertical']).sum()),flush=True);assert not (tex&(code==0)).any(),'direct tag exposed under synthetic appearance';assert not (tex&q['vertical']).any(),'1D UV on a wall'
raw=np.load(X.parent/'round2'/'ground_d/out'/site/'Terrain.npz');old=raw['evidence'];assert np.array_equal(code,np.where((tex|q['moved'])&(old==0),1,old));assert np.array_equal(np.array(m['evidence_slots'])[index],code);assert np.array_equal([v.value for v in m.attributes['geometric_source'].data],old);assert np.array_equal([v.value for v in m.attributes['cover_inferred'].data],tex)
for mat in m.materials:
 if mat.get('inferred_colour'):
  nodes=mat.node_tree.nodes;bsdf=next(n for n in nodes if n.type=='BSDF_PRINCIPLED');t=bsdf.inputs['Base Color'].links[0].from_node;u=t.inputs['Vector'].links[0].from_node;assert t.type=='TEX_IMAGE' and t.image.packed_file and u.type=='UVMAP' and u.uv_map=='cover'
for i,k in enumerate(m['evidence_slots']):assert e.material_slots[i].material.name.startswith('来源 %d · '%k)
print('EVIDENCE_OK',site,int(tex.sum()),np.bincount(code,minlength=4),flush=True)
