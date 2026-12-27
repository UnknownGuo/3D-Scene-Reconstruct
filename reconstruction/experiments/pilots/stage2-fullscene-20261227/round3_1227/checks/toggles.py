import sys,bpy,hashlib,json,numpy as np
from pathlib import Path
X=Path(__file__).resolve().parents[1];s=bpy.context.scene;site=s['site'];bpy.context.window.view_layer=s.view_layers[2];vl=bpy.context.view_layer;vl.update();objects={o['stable_id']:o for o in vl.objects if o.type=='MESH'};assert len(objects)==sum(o.type=='MESH' for o in vl.objects);g=bpy.data.node_groups['R2 · 来源分层开关'];missing=[ob.name for ob in objects.values() if not any(m.type=='NODES'and m.node_group==g for m in ob.modifiers)];assert not missing,missing[:10]
counts={};mask={};assert not bpy.data.libraries and not any(i.source=='FILE'and not i.packed_file for i in bpy.data.images)
for k,o in objects.items():
 assert o.get('source_role')==3,k;assert o.data==s.view_layers[0].objects[k].data,k
 a=np.empty(len(o.data.polygons),'i4');o.data.attributes['source_code'].data.foreach_get('value',a);assert np.all((a>=0)&(a<4));mask[k]=np.bincount(a,minlength=4)
 if k.startswith('plant_'):
  assert 'morph_candidate'in o and 'photo_scope'in o and o['radio_scope']=='omitted';assert o['morph_candidate']==s.objects[k]['morph_candidate']
for i,tag in enumerate(['observed','inferred','placeholder','unknown']):
 n=g.nodes['hide_'+tag];assert not n.boolean;n.boolean=True;vl.update();dg=bpy.context.evaluated_depsgraph_get();num=0
 for k,o in objects.items():
  before=len(o.data.polygons);after=len(o.evaluated_get(dg).data.polygons);assert before-after==mask[k][i],(k,tag,before-after,mask[k][i]);num+=before-after
 counts[tag]=num;n.boolean=False;vl.update()
print('TOGGLES',site,len(objects),counts,flush=True)
