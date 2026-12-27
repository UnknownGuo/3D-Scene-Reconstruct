from pathlib import Path
import bpy,numpy as np,json,hashlib
X=Path(__file__).resolve().parents[1];R=X/'stemstudy12';s=bpy.context.scene;site=s['site'];src=Path(bpy.data.filepath);D=X/'stem13'/site;H=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();L=lambda p:json.loads(p.read_text());f=R/'fit13.json';fit=L(f);orig=R/'display'/(site+'.npz');assert H(orig)==fit['display']and H(src)==str(np.load(orig)['model']);key=R/'fit13.npz';assert H(key)==fit['mesh'];goal=np.load(key);rows=fit['rows'];edit=[k for k,v in rows.items()if v['extend']>0];assert all(q['contact'] and not q['blocked'] and not q['rays'] and q['xy']==0 for q in rows.values());assert src==X/'native11'/site/'model.blend';D.mkdir(parents=True,exist_ok=False)
def update():
 for v in bpy.context.scene.view_layers:v.update()
def snapshot():
 update();return {u.name:(np.array(u.matrix_world),u.data.name if u.data else None)for u in bpy.context.scene.objects}
def data(o):
 m=o.data;v=np.empty((len(m.vertices),3),'f4');m.vertices.foreach_get('co',v.ravel());M=np.array(o.matrix_world);w=(v@M[:3,:3].T+M[:3,3]).astype('f4');m.calc_loop_triangles();idx=np.empty((len(m.loop_triangles),3),'i4');m.loop_triangles.foreach_get('vertices',idx.ravel());return v,w,idx
before=snapshot();D5=H(src);names={p+k for p in ('','EV_')for k in edit};assert names<=before.keys();bg={k:before[k]for k in set(before)-names}
for k in edit:
 o=s.objects[k];ev=s.objects['EV_'+k];assert o.data==ev.data;v,w,t=data(o);assert np.array_equal(w,np.load(orig)['v'+k]);assert np.array_equal(t,goal['f'+k]);hi=w[:,2]==w[:,2].max();M=np.asarray(o.matrix_world);assert abs(M[2,2])>1e-8 and np.max(abs(M[:2,2]))<1e-8;v[hi,2]+=rows[k]['extend']/M[2,2];mesh=o.data.copy();mesh.vertices.foreach_set('co',v.ravel());mesh.update();o.data=mesh;ev.data=mesh
 for b in (o,ev):b['inferred_crown_contact_m']=rows[k]['extend'];b['display_geometry_source']='inferred';b['support_parent']=rows[k]['parent']
s['support_ablation']='Diagnostic only; inherited baseline metadata, new support patches are inferred';s['support_plan']=H(f);s['parent_ledger']=s['r3_ledger'];del s['r3_ledger'];out=D/'model.blend';bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True);bpy.ops.wm.open_mainfile(filepath=str(out),load_ui=False,use_scripts=False);after=snapshot();assert set(before)==set(after);errs=[k for k in before if not np.array_equal(before[k][0],after[k][0])or(k in bg and bg[k][1]!=after[k][1])];assert not errs;pack={};drift=0.
for k in rows:
 o=bpy.context.scene.objects[k];m,w,t=data(o);assert np.array_equal(t,goal['f'+k]);assert o.data==bpy.context.scene.objects['EV_'+k].data;assert np.array_equal(w[:,:2],goal['v'+k][:,:2]);drift=max(drift,float(abs(w-goal['v'+k]).max()));pack['v'+k]=w;pack['f'+k]=t
assert drift<.00001;np.savez_compressed(D/'cold.npz',**pack);rec=dict(code=H(Path(__file__)),base=D5,blend=H(out),plan=H(f),before_after_errors=errs,changed=sorted(edit),samples=sorted(rows),neighbors=len(bg),maxworld=drift,export=H(D/'cold.npz'));(D/'verdict.json').write_text(json.dumps(rec,indent=1,sort_keys=True));print('FRESH',site,len(rows),len(edit),len(bg),drift)
