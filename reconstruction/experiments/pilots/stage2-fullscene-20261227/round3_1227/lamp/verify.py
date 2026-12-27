"""In-memory D5 trials. Optional independent Blender save/reopen in this test only."""
from pathlib import Path
import bpy, json, sys, runpy, time, hashlib, subprocess
import numpy as np
from collections import Counter
from mathutils import Vector
L=Path(__file__).resolve().parent
mod=runpy.run_path(str(L/'apply.py'))
args=sys.argv[sys.argv.index('--')+1:]
out=L/args[0];assert out.parent==L and not out.exists();out.mkdir()
full='--reopen' in args
sites=('b_block','village_farm','reservoir','industrial','plymouth','vineyard','a_full')


def get(arr,key,n=1,dtype='i4'):
    a=np.empty(len(arr)*n,dtype); arr.foreach_get(key,a); return a


def snapshot():
    objs={}; data={}
    for ob in bpy.data.objects:
        ge=None
        if ob.type=='MESH':
            me=ob.data
            if me.name not in data:
                key=hashlib.sha256()
                for a in (get(me.loops,'vertex_index'),get(me.polygons,'loop_start'),get(me.polygons,'material_index')):
                    key.update(a)
                data[me.name]=(key.hexdigest(),hashlib.sha256(get(me.vertices,'co',3,'f4')).hexdigest())
            ge=(me.name,*data[me.name])
        tags=tuple(sorted((k,str(v)) for k,v in ob.items() if k!='r3_lamp' and not str(v).startswith('<')))
        objs[ob.name]=(tuple(np.array(ob.matrix_basis).ravel()),tags,ge,tuple(m.name for m in ob.material_slots),ob.parent and ob.parent.name)
    return objs


def geometry(o):
    v=get(o.data.vertices,'co',3,'f4').reshape(-1,3).astype(float)
    return v+np.array(o.matrix_basis)[:3,3]


def cgal(v,f):
    inp='OFF\n%d %d 0\n'%(len(v),len(f))+''.join('%.17g %.17g %.17g\n'%tuple(p) for p in v)+''.join('3 %i %i %i\n'%tuple(p) for p in f)
    r=subprocess.run([str(Path('checks/cgal').resolve())],input=inp,text=True,capture_output=True)
    return r.returncode==0 and r.stdout.split()==['1','0']


def check(st,report,site,verify_mesh):
    ss=snapshot(); assert set(ss)==set(st)
    edited={p+x['id'] for x in report['records'] if x['changed'] for p in ('','EV_')}
    diffs={k for k in ss if ss[k]!=st[k]}
    assert diffs==edited,('unexpected changes',len(diffs),len(edited),sorted(edited^diffs)[:10])
    lamps=[];errors=[]
    for e in report['records']:
        k=e['id']; o=bpy.data.objects[k]; ev=bpy.data.objects['EV_'+k]
        v=geometry(o);old=np.load(Path('seat_v5',site,k+'.npz'))['v'].astype(float)
        assert np.array_equal(v,geometry(ev)) and o.data==ev.data
        assert o.get('kind')==e['kind'] and e['classification']['winner']==e['kind']
        assert not e['classification']['changed']
        assert o['source_role']==0 and ev['source_role']==3
        if not e['changed']:
            assert np.max(abs(old-v))<.000002 and 'r3_lamp' not in o
            continue
        assert e['kind']=='lamp' and e['reason']=='inferred_road_side'
        assert json.loads(o['r3_lamp'])==e==json.loads(ev['r3_lamp'])
        for name in (k,'EV_'+k):
            assert ss[name][:2]==st[name][:2] and ss[name][2][:2]==st[name][2][:2] and ss[name][3:]==st[name][3:]
        fixed=old[:,2]<old[:,2].min()+.50
        foot_error=np.max(abs(old[fixed]-v[fixed]));assert foot_error<2e-6 and np.max(abs(old[:,2]-v[:,2]))<2e-6
        # Axis verification independent of the solver: motion of the entire upper
        # cage's XY centroid, not the rim extrema used in proposal construction.
        scale=min(1.,np.ptp(old[:,2])/3.870435901059278)
        top=old[:,2]>old[:,2].max()-.88*scale
        r=v[top].mean(0)-old[top].mean(0);t=np.asarray(e['road']['normal'])
        err=np.degrees(np.arccos(np.clip(r[:2]@t/np.linalg.norm(r[:2]),-1,1)))
        assert err<3 and r[:2]@t>.1 and e['after']['error_deg']<2
        assert abs(np.linalg.norm(r[:2])-e['offset_m'])<.015
        olddist=np.linalg.norm(old[top]-old[top][0],axis=1); newdist=np.linalg.norm(v[top]-v[top][0],axis=1)
        rigid_err=np.max(abs(olddist-newdist));assert rigid_err<1e-5
        # Recast in actual edited scene, not against the staging scene.
        # This catches e.g. a newly rotated crossbar intercepting a steep ray.
        block=[];deps=bpy.context.evaluated_depsgraph_get()
        for j,q in enumerate(e['rays']):
            if not q['clear']: continue
            end=np.array(q['xyz'])+[0.,0.,.07]; start=np.array(e['test_origin'])
            vec=end-start; ln=float(np.linalg.norm(vec))
            hit,pt,normal,fi,other,_=bpy.context.scene.ray_cast(deps,start,vec/ln,distance=ln)
            if hit: block.append((j,other.name))
        if block:errors.append((k,'after block',block))
        valid=None
        if verify_mesh:
            faces=get(o.data.loops,'vertex_index').reshape(-1,3)
            valid=cgal(v,faces)
            if not valid:errors.append((k,'CGAL invalid'))
        lamps.append(dict(id=k,base_err=float(foot_error),independent_err_deg=float(err),rigid_err=float(rigid_err),cgal=valid))
    return dict(all_objects=len(st),untouched=len(st)-len(edited),checked=lamps,errors=errors)


allrows=[];errors=[]
for s in sites:
    start=time.time();d=out/s;d.mkdir()
    path=Path('assembled_d5',s,'model.blend').resolve(); before=path.stat()
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False)
    st=snapshot();ts=time.time(); res=mod['apply'](s);elapsed=time.time()-ts
    (d/'result.json').write_text(json.dumps(res,allow_nan=False,indent=1))
    print('APPLY',s,round(elapsed,3),res['lamps'],res['poles'],Counter(e['reason'] for e in res['records']),flush=True)
    a=check(st,res,s,not full)
    if full:
        testfile=d/'copy.blend'
        bpy.ops.wm.save_as_mainfile(filepath=str(testfile),compress=True,check_existing=False,relative_remap=False)
        bpy.ops.wm.open_mainfile(filepath=str(testfile),load_ui=False)
        a=check(st,res,s,True)
    assert path.stat().st_mtime_ns==before.st_mtime_ns and path.stat().st_size==before.st_size
    a.update(site=s,seconds=time.time()-start,apply_seconds=elapsed,reopened=full)
    print('VERIFY',s,round(a['seconds'],2),a['all_objects'],a['errors'],flush=True)
    (d/'checks.json').write_text(json.dumps(a,allow_nan=False,indent=1))
    allrows+=res['records'];errors+=a['errors']
counts=Counter(x['kind'] for x in allrows); print('TOTAL',counts,Counter(e['reason'] for e in allrows),errors,flush=True)
assert counts=={'lamp':205,'pole':46} and not errors
(out/'PASS.json').write_text(json.dumps(dict(counts=counts,reopened=full,blender=bpy.app.version_string,apply_sha256=hashlib.sha256((L/'apply.py').read_bytes()).hexdigest())))
