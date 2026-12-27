"""Independent Blender process. Verify every instance and point in the reopened assemblies."""
import sys,os
sys.path.insert(0,os.path.join(os.environ['V4'],'src'))
from bcommon4 import *
def hostcheck(o,h,kind):
    v=worldverts(o)
    mesh=o.data;mesh.calc_loop_triangles()
    split=int(h['wall_count'])
    section=slice(None,split)if kind=='wall'else slice(split,None)
    f=h['f'][section];mat=h['mat'][section]
    tris=mesh.loop_triangles
    need(len(tris)==len(f),(o.name,len(tris),len(f)))
    ids=np.empty(len(tris)*3,'i');tris.foreach_get('vertices',ids)
    m=np.empty(len(tris),'i');tris.foreach_get('material_index',m)
    delta=float(np.max(np.abs(v[ids.reshape(-1,3)]-h['v'][f])))
    need(delta<.00024 and np.array_equal(m,mat),('wrong topology or mat',o.name,delta))
    return delta
def check(path,loc,seal,keys,ref,scene):
    receipt=parse(path.with_suffix('.receipt.json'))
    need(receipt['sha']==digest(path),'file drift')
    if seal:need(receipt['lock']==digest(loc/'locked.json'),'stale export')
    open_blend(path,True)
    need(C.scene.name==NEW and set(B.scenes.keys())=={NEW,OLD},('defaults',path,C.scene.name,B.scenes.keys()))
    sc=C.scene;original=B.scenes[OLD];original.view_layers[0].update()
    need(json.loads(sc['lod3_buildings'])==keys and not sc['formal']and sc['decision_sha']==receipt['lock'],'wrong view')
    need(sc.unit_settings.system=='METRIC'and abs(sc.unit_settings.scale_length-1)<.00001,'scale')
    need(not len(B.libraries),'external dependency')
    want={k.split('/')[1]+'.'+p for k in keys for p in ('roof','wall')}
    baseline=ref['signatures']if scene else {n:ref['signatures'][n]for n in want}
    need({o.name for o in original.objects if o.type=='MESH'}==set(baseline),'baseline objects')
    for n,sig in baseline.items():need(signature(original.objects[n])==sig,('baseline hash',path,n))
    shown=views(sc);unaffected=(ref['visible']-want) if scene else set()
    expected=set(unaffected);groups={};count=0;measurements=[];checks=[];groups_by_kind={}
    for k in keys:
        m,h=spec(loc,seal,k);bid=k.split('/')[1]
        for name in ['wall','roof']:
            key=bid+'.'+name;o=sc.objects['V4.'+key]
            need(o['v4_host']==key and o.data!=original.objects[key].data,'not independent')
            checks.append(hostcheck(o,h,name))
            expected.add(o.name)
        for obj in m['objects']:
            if not obj['active']:continue
            uid=(bid,obj['id']);groups[uid]=obj
            groups_by_kind[obj['kind']]=groups_by_kind.get(obj['kind'],0)+1
            count+=len(obj['parts'])
    visited=set();empty=set()
    for o in sc.objects:
        if 'lod3_id'not in o:continue
        uid=(o['parent_id'],o['lod3_id'])
        spec0=groups[uid]
        if o.type=='EMPTY':
            need(uid not in empty and o['kind']==spec0['kind']and json.loads(o['evidence'])==serialized('',spec0),'metadata')
            empty.add(uid);continue
        need(o.type=='MESH'and o.data.users==1 and o['source']=='inferred'and not o['em_eligible'],'mesh provenance')
        need(o.parent['lod3_id']==o['lod3_id']and o.parent['parent_id']==o['parent_id'],'part parent')
        key=uid+(o['part_index'],)
        need(key not in visited,'duplicate part')
        visited.add(key);expected.add(o.name)
        p=spec0['parts'][o['part_index']]
        need(o['role']==p['name']and o['material_label']==p['mat']and o['basis']==p['basis'],'part metadata')
        v,f=exact(p);xyz=v@np.array(p['rotation']).T+p['pos']
        wp=worldverts(o);err=float(np.max(np.abs(wp-xyz)))
        need(err<.00024,(o.name,err))
        need(len(o.data.polygons)==len(f)and len(o.data.materials)==1 and o.data.materials[0].name=='LoD3 · '+p['mat'],'primitive or color')
        loops=np.empty(len(o.data.loops),'i');o.data.loops.foreach_get('vertex_index',loops)
        need(np.array_equal(loops,np.fromiter((j for face in f for j in face),dtype='i')),'face index order')
        measurements.append(err)
    need(len(visited)==count and empty==set(groups),'missing assemblies')
    need(shown==expected,('unexpected visibility',sorted(shown-expected)[:5],sorted(expected-shown)[:5]))
    need(len(sc.objects)==receipt['objects'],'lost object')
    result=dict(sha=receipt['sha'],parts=count,keys=keys,visible=len(shown),kinds=groups_by_kind,groups=len(groups),
          max_part_io_m=max(measurements,default=0),max_host_io_m=max(checks),baseline_meshes=len(baseline),
          independent_meshes=True,registered=True,formal=False,blender=bpy.app.version_string)
    archive(path.with_suffix('.verified.json'),result)
    print('VERIFIED',path.relative_to(root),count,len(groups),round(result['max_part_io_m'],7),flush=True)
def process():
    mode,loc,seal,keys=rootargs()
    for site in sorted({k.split('/')[0]for k in keys}):
        need(digest(input_file(site))==cohort['sites'][site]['blend'],'baseline source')
        open_blend(input_file(site))
        ref=dict(signatures={o.name:signature(o)for o in C.scene.objects if o.type=='MESH'},visible=views(C.scene))
        selected=[k for k in keys if k.split('/')[0]==site]
        if 'scene'not in mode:
            for k in selected:check(loc/k/'Building.blend',loc,seal,[k],ref,False)
        if 'single'not in mode:check(loc/site/'Scene.blend',loc,seal,selected,ref,True)
    print('CHECKED',mode,len(keys))
if __name__=='__main__':process()
