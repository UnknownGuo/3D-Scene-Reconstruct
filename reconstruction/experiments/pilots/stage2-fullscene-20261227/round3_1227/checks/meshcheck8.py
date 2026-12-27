from pathlib import Path
import bpy,numpy as np,json,hashlib,sys,subprocess
def cgal(v,f):
    inp='OFF\n%d %d 0\n'%(len(v),len(f))+''.join('%.17g %.17g %.17g\n'%tuple(p) for p in v)+''.join('3 %i %i %i\n'%tuple(p) for p in f)
    r=subprocess.run([str(Path('checks/cgal').resolve())],input=inp,text=True,capture_output=True)
    return r.returncode==0 and r.stdout.split()==['1','0']



X=Path(__file__).resolve().parents[1];D=X/'assess8'/sys.argv[sys.argv.index('--')+1];D.mkdir(exist_ok=True);s=bpy.context.scene;site=s['site'];d=X/'joined8'/site;S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();q=json.loads((d/'delta.json').read_text());assert s['r3_ledger']==S(d/'delta.json');vl=s.view_layers[0];vl.update();res={}
for z in q['lamp']['records']:
 if not z['changed']:continue
 k=z['id'];o=vl.objects[k];M=np.array(o.matrix_world);m=o.data;v=np.empty(3*len(m.vertices),'f4');m.vertices.foreach_get('co',v);v=v.reshape(-1,3)@M[:3,:3].T+M[:3,3];m.calc_loop_triangles();f=np.empty(3*len(m.loop_triangles),'i4');m.loop_triangles.foreach_get('vertices',f);f=f.reshape(-1,3);assert k not in res and m==s.objects['EV_'+k].data;res[k]=dict(valid=cgal(v,f),faces=len(f),geo=hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest())
assert len(res)==q['n']['changed'];p=D/(site+'.json');assert not p.exists();p.write_text(json.dumps(dict(rows=res,model=S(bpy.data.filepath),code=S(__file__),test=S('checks/cgal'))));print('CGAL',site,len(res),sum(x['valid']for x in res.values()),flush=True)
