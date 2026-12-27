"""Verify what the reopened *default view* actually draws, not just the radio labels."""
import bpy,numpy as np, json,hashlib
from pathlib import Path
p=Path(bpy.data.filepath);d=p.parent
read=lambda p:json.loads(p.read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();md=read(d/'rt/manifest.json');plan=read(d/'display.json');ids=[x['parent'] for x in plan['extras'] if x['kind']=='mullion'];assert ids
out={};s=bpy.context.scene
for parent in ids:
 light=next(x for x in plan['extras'] if x['kind']=='skylight' and x['parent']==parent and x.get('rt_omit'));frame=next(x for x in plan['extras'] if x['kind']=='mullion' and x['parent']==parent);a=s.objects[parent];m=a.data
 def labels(m,k):
  u=np.empty(len(m.polygons),'i4');m.attributes[k].data.foreach_get('value',u);return u
 roles=labels(m,'surface_role');radio=labels(m,'radio_class');roof=roles==md['roles'].index('roof');slots=np.empty(len(roles),'i4');m.polygons.foreach_get('material_index',slots);actual=np.array([o.material.get('radio_material')for o in a.material_slots])[slots]
 assert set(actual[roof])=={'field_roof_metal'},(parent,'visible unrectified fringe',set(actual[roof]));assert len(np.unique(radio[roof]))>1,'lost RF partition';assert m.attributes.get('display_class') is not None;dcode=labels(m,'display_class');assert np.array_equal(radio[~roof],dcode[~roof]);assert (dcode[roof]==md['material_names'].index('roof_metal')).all()
 for t,code in [(light,'glass'),(frame,'metal')]:
  ob=s.objects[t['id']];assert not ob.hide_render and ob.parent==a;assert all(o.material.get('radio_material')=='field_'+code for o in ob.material_slots);assert t['evidence']['seated'];assert t['evidence']['agreement']>t['evidence']['prior_agreement']
 out[parent]=dict(roof_faces=int(roof.sum()),display_materials=sorted(set(actual[roof])),rf_classes=sorted(set(md['material_names'][j]for j in radio[roof])),corrected=int(np.sum(radio!=dcode)),seat_m=light['evidence']['max_contact_m'],geometry_sha=light['mesh_sha'],frame_sha=frame['mesh_sha'])
(d/'underlay.json').write_text(json.dumps(dict(sha=sha(p),manifest=sha(d/'rt/manifest.json'),verify=sha(Path(__file__)),parents=out),indent=2));print('SUBSTRATE',out)
