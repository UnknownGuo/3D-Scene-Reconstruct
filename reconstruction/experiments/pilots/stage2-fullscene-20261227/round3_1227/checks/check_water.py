import bpy,sys,hashlib,json,numpy as np
from pathlib import Path
x=Path(__file__).resolve().parents[1];s=bpy.context.scene;assert s['site']=='reservoir';q=json.loads((x/'vision/water.json').read_text());rows={k:r for k,r in q['rows'].items()if r['place_layer']}
assert set('plant_'+k for k in rows)=={o.name for o in s.view_layers[0].objects if o.name.startswith('plant_')},'water samples missing'
for k,r in rows.items():
 o=s.objects['plant_'+k];assert o.get('geom_source')=='inferred' and o['radio_scope']=='omitted' and o['evidence_key']==r['single_ticket'];assert o.data==s.objects['EV_plant_'+k].data
 z=np.array(o.matrix_world)[:3,3];assert np.linalg.norm(z-np.array(r['xyz'])-[0,0,r['offset']])<.00001
 for v in o.data.vertices:assert abs(v.co[2])<.000001 and np.linalg.norm(v.co[:2])<=r['radius']+.00001
for k in q['rows']:
 if k.startswith('AQ_'):assert s.objects[k]['spectral_only']==True and s.objects[k].get('radio_scope')!='included'
print('WATER-SAMPLES',len(rows))
