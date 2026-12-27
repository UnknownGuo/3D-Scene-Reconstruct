from pathlib import Path
import sys,bpy,json,hashlib,numpy as np
X=Path(__file__).resolve().parents[1];sys.path.insert(0,str(X/'arch'));import apply as ar
mode,version=sys.argv[sys.argv.index('--')+1:][:2];D=X/'archlab'/version;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();L=lambda p:json.loads(p.read_text());s=bpy.context.scene;site=s['site'];d=D/site;votes=L(D/'votes.json');base=X/'matched9'/site;m=L(base/'rt/manifest.json');V=L(base/'verified.json');chosen={t['id']:t for t in votes.values() if t['site']==site and t['use']};assert chosen
for vl in s.view_layers:vl.update()
def audit():
 out={}
 for ob in s.view_layers[0].objects:
  if ob.type!='MESH':continue
  b=ob.data;v=np.empty(len(b.vertices)*3,'f4');b.vertices.foreach_get('co',v);f=np.empty(len(b.loops),'i4');b.loops.foreach_get('vertex_index',f);ix=np.empty(len(b.polygons),'i4');b.polygons.foreach_get('material_index',ix);out[ob.name]=[ar.digest(v),ar.digest(f),ar.digest(np.asarray(ob.matrix_world)),ar.digest(ix),[x.name for x in b.materials]]
 return out
if mode=='make':
 assert S(bpy.data.filepath)==V['model'];d.mkdir(exist_ok=False);(d/'before.json').write_text(json.dumps(audit(),sort_keys=True))
 for k,t in chosen.items():
  o=s.objects[k];q=s.objects['EV_'+k];assert o.data==q.data and ar.facet_sha(o.data)==V['shells'][k];a=o.data;assert ar.digest(ar.get(a)[0])==t['tri_sha256'];idx=np.flatnonzero((ar.field(a,'surface_role')==m['roles'].index('roof'))&(ar.field(a,'region_id')==t['group']));assert idx.tolist()==t['faces'];ar.bind(o,q,[t],m)
  for obj in (o,q):obj['material_evidence']='inferred: registered GPT pairs + 4-view visual crosscheck, unverified';obj['material_arm']=S(D/'votes.json')
 s['base_r3_ledger']=s['r3_ledger'];del s['r3_ledger'];s['edition']='R3 material experiment / HOLD';s['triage']=S(D/'votes.json');bpy.ops.wm.save_as_mainfile(filepath=str(d/'model.blend'),compress=True)
else:
 assert mode=='check' and s['triage']==S(D/'votes.json');a=L(d/'before.json');b=audit();assert set(a)==set(b);assert {k for k in a if a[k]!=b[k]}==set(chosen);assert all(a[k][:3]==b[k][:3]for k in a);rows={}
 for k,t in chosen.items():
  o=s.objects[k];q=s.objects['EV_'+k];me=o.data;assert q.data==me;f,ix=ar.get(me);radio=ar.field(me,'radio_class');assert np.flatnonzero(radio!=0).tolist()==t['faces'];rows[k]=ar.facet_sha(me);assert all(me.materials[ix[j]].get('radio_material')=='field_'+t['material']and q.material_slots[ix[j]].link=='OBJECT'for j in t['faces']);assert o['material_arm']==s['triage']
 (d/'reopen.json').write_text(json.dumps(dict(model=S(bpy.data.filepath),base=V['model'],votes=S(D/'votes.json'),neighbors_changed=0,changed=rows),sort_keys=True));print('REOPENED',len(b),len(chosen),flush=True)
