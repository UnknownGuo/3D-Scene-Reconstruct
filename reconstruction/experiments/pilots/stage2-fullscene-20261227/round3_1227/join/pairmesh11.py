from pathlib import Path
import bpy,numpy as np,json,hashlib,sys,subprocess
def cgal(v,f):
    inp='OFF\n%d %d 0\n'%(len(v),len(f))+''.join('%.17g %.17g %.17g\n'%tuple(p) for p in v)+''.join('3 %i %i %i\n'%tuple(p) for p in f)
    r=subprocess.run([str(Path('checks/cgal').resolve())],input=inp,text=True,capture_output=True)
    return r.returncode==0 and r.stdout.split()==['1','0']



X=Path(__file__).resolve().parents[1];import shutil
root=X/sys.argv[sys.argv.index('--')+1];s=bpy.context.scene;site=s['site'];d=X/'built11'/site;old=X/'joined8'/site;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();L=lambda p:json.loads(p.read_text());q=L(d/'delta.json');assert s['r3_ledger']==S(d/'delta.json');vl=s.view_layers[0];vl.update();out=root/site;sub=out/'pair';sub.mkdir(parents=True,exist_ok=False);objects={t['id']:t for t in L(old/'rt/manifest.json')['objects']};rows={t['id']:t for t in q['lamp']['records'] if t['changed']};selection={k:'lamp' for k in rows};boxes=[];bad=[];receipts={}
def read(k):
 o=vl.objects[k];M=np.array(o.matrix_world);m=o.data;v=np.empty(3*len(m.vertices),'f4');m.vertices.foreach_get('co',v);v=(v.reshape(-1,3)@M[:3,:3].T+M[:3,3]).astype('<f4');m.calc_loop_triangles();f=np.empty(3*len(m.loop_triangles),'i4');m.loop_triangles.foreach_get('vertices',f);return v,f.reshape(-1,3)
for k,t in rows.items():
 v,f=read(k);pts=np.vstack([objects[k]['bbox_m'],v,t['test_origin'],[r['xyz']for r in t['rays']]]);boxes.append([pts.min(0)-.15,pts.max(0)+.15])
if boxes:
 b=np.asarray(boxes)
 for k,t in objects.items():
  if t['kind']!='canopy':continue
  v,f=read(k);P=np.vstack([t['bbox_m'],v]);lo=P.min(0);hi=P.max(0)
  if np.any(((b[:,1]>=lo)&(b[:,0]<=hi)).all(1)):selection[k]='canopy'
for k,role in selection.items():
 v,f=read(k);assert objects[k]['kind']==role;v[v==0]=0;valid=cgal(v,f)
 if not valid:bad.append(k)
 file=sub/(k+'.npz');np.savez_compressed(file,v=v,f=f);receipts[k]=dict(faces=len(f),vertices=len(v),valid=valid,hash=S(file))
print('PAIRED',site,len(rows),len(selection),len(bad),bad[:12],flush=True);p=out/'geometry.json';p.write_text(json.dumps(dict(site=site,selected=selection,receipts=receipts,display=S(bpy.data.filepath),src=S(__file__),bad=bad,rule='For every moved light, pick all crowns whose combined display and RT AABB intersects its combined housing + five beam AABB with 15cm guard, no site whitelist.'),sort_keys=True));
shutil.copyfile(old/'proxy.json',out/'proxy.json')
for name in ['model.blend','verified.json','delta.json']:
 if (d/name).is_file():shutil.copyfile(d/name,out/name)