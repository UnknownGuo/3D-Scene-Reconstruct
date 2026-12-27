"""Read back all three Blender layers and exercise a real edit without saving."""
import sys,bpy,os
import json,hashlib
import numpy as np
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).parent))
from rtmodel import readmesh,digest,FACETS
here=Path(sys.argv[-1]).resolve();rt=here/'rt'
s=bpy.context.scene
md=json.loads((rt/'manifest.json').read_text());src=np.memmap(rt/'faces.bin',mode='r',dtype=FACETS)
def req(c,why):
    if not c:raise ValueError(why)
def take(arr,field,dtype,n=1):
    q=np.empty(n*len(arr),dtype)
    if len(q):arr.foreach_get(field,q)
    return q if n==1 else q.reshape(-1,n)
def record(lay):
    objects={x['stable_id']:x for x in lay.objects if x.type=='MESH'}
    req(len(objects)==sum(x.type=='MESH'for x in lay.objects),'duplicate record')
    return objects
def geo(ob,v,f,attr):
    m=ob.data
    req(len(m.loops)==len(f)*3 and len(m.polygons)==len(f)and len(m.vertices)==len(v),(ob.name,len(m.loops),len(f)))
    x=take(m.vertices,'co',np.float32,3);a=np.asarray(ob.matrix_world)
    tri=take(m.loops,'vertex_index',np.int32).reshape(-1,3)
    req(np.array_equal(tri,f),('face index changed',ob.name))
    req(np.array_equal(take(m.polygons,'loop_start',np.int32),np.arange(0,3*len(f),3,dtype=np.int32)),'polygon starts')
    maxd=0.;n=80000
    for i in range(0,len(x),n):
        err=np.linalg.norm(x[i:i+n]@a[:3,:3].T+a[:3,3]-v[i:i+n],axis=1)
        maxd=max(maxd,float(np.max(err)))
    req(maxd<.0005,(ob.name,maxd))
    for k,key in zip(('source_code','region_id','radio_class','surface_role'),('evidence','group','material','role')):
        q=m.attributes[k]
        req(q.domain=='FACE'and q.data_type=='INT'and np.array_equal(take(q.data,'value',np.int32),attr[key]),(ob.name,k,'changed attribute'))
    req(not take(m.polygons,'use_smooth',np.bool_).any(),(ob.name,'normal interpolation'))
    return maxd
def evcheck(ob):
    m=ob.data;n=take(m.polygons,'material_index',np.int32)
    settings=np.array([int(a.material.name.split(' ')[1])for a in ob.material_slots])
    req(all(a.link=='OBJECT'for a in ob.material_slots)and np.array_equal(settings[n],take(m.attributes['source_code'].data,'value',np.int32)),(ob.name,'source colors'))
def run():
    req(s['site']==md['site']and s['stage']==md['stage']and s.unit_settings.scale_length==1.,'scene ID/scale')
    req(len(s.view_layers)==3 and all(x.name.startswith('0'+str(i))for i,x in enumerate(s.view_layers,1)),'view layer contract')
    for lay in s.view_layers:lay.update()
    full,edit,ev=map(record,s.view_layers)
    req(set(full)=={x['id']for x in md['objects']} and len(full)==md['object_count'],('physical object IDs',len(full),len(md['objects'])))
    req(set(edit)==set(ev)==set(md['entities']),('authoring IDs',len(edit),len(ev),len(md['entities'])))
    req(bpy.context.window.view_layer.name.startswith('01'),'startup layer')
    totals=Counter();protos={};distinct=set();worst=0.;alts=[];controllers={}
    for i,it in enumerate(md['objects']):
        key=it['id'];a=full[key];entity=md['entities'][it['entity']]
        req(a.name==key and a['kind']==it['kind'] and a['physical_material']==it['material']and a['entity_id']==it['entity'],('identity',key))
        p=it['face_start'];attr=src[p:p+it['faces']]
        v,f=readmesh(rt/it['mesh']);req(digest(attr)==it['face_labels_sha256'],'hash')
        worst=max(worst,geo(a,v,f,attr))
        totals[it['kind']]+=1
        if it['kind']=='terrain':continue
        b=edit[key];e=ev[key]
        req(b.data==e.data and np.allclose(np.array(b.matrix_world),np.array(e.matrix_world),atol=.00005),('evidence alignment',key))
        evcheck(e)
        req(b.data.as_pointer()not in distinct,('edit mesh not independent',key));distinct.add(b.data.as_pointer())
        parent=entity['meta'].get('parent')
        if parent and key!=parent:
            req(a.parent==full[parent]and b.parent==edit[parent]and e.parent==ev[parent],('assembly',key,parent))
        if it['prototype']:
            template=it['prototype'];alts.append(key)
            req(a.data!=b.data and b['prototype']==template and a['prototype']==template,('prototype identity',key))
            protos.setdefault(template,a.data)
            req(protos[template]==a.data,('shared master',key))
            worst=max(worst,geo(b,v,f,attr))
        else:req(a==b,('base',key))
        if not i%500:print('validated',i,key,flush=True)
    req(len(distinct)==len(edit)-1,'single user count')
    v,f=readmesh(rt/md['terrain']['file'])
    with np.load(rt/'topology/surface.npz')as q:
        att=np.empty(len(f),FACETS)
        for k in att.dtype.names:att[k]=q['groups'if k=='group'else k]
        for it in md['objects']:
            if it['kind']!='terrain':continue
            vv,ff=readmesh(rt/it['mesh']);ix=q[it['id']+'_index'];ic=q[it['id']+'_faces']
            req(np.array_equal(v[ix],vv)and np.array_equal(ix[ff],f[ic]),'terrain patch mismatch')
            p=it['face_start'];req(np.array_equal(src[p:p+it['faces']],att[ic]),'terrain labels mismatch')
        req(np.array_equal(np.sort(np.concatenate([q[it['id']+'_faces']for it in md['objects']if it['kind']=='terrain'])),np.arange(len(f))),'missing or repeated terrain face')
    worst=max(worst,geo(edit['Terrain'],v,f,att))
    req(ev['Terrain'].data==edit['Terrain'].data,'master reference')
    evcheck(ev['Terrain'])
    # Switch to the actual engineering layer. Modify one vertex of each distinct prototype without saving.
    bpy.context.window.view_layer=s.view_layers[1]
    tested=set()
    for key in alts+list(edit):
        a=edit[key];tag=a.get('prototype',a['kind'])
        if tag in tested:continue
        tested.add(tag)
        meshes=[x.data for k,x in edit.items()if k!=key]
        if key in full and full[key]!=a:meshes.append(full[key].data)
        pre=[tuple(x.vertices[0].co)for x in meshes]
        before=tuple(a.data.vertices[0].co)
        a.data.vertices[0].co.x+=.125
        req(tuple(a.data.vertices[0].co)!=before and pre==[tuple(x.vertices[0].co)for x in meshes],('edit isolation',key))
        a.data.vertices[0].co=before
    req(md['object_count']==len(full),'inventory mismatch')
    with (here/'model.blend').open('rb')as f:nonce=hashlib.file_digest(f,'sha256').hexdigest()
    summary=dict(status='pass',version=bpy.app.version_string,scope=md['export_scope'],site=md['site'],stage=md['stage'],
                 full=len(full),edit=len(edit),evidence=len(ev),kinds=dict(totals),rt_faces=md['faces'],templates=len(protos),
                 edits=len(tested),checked_prototypes=sorted(tested),separate_edit_meshes=len(distinct),max_vertex_m=worst,
                 terrain_all_faces_once=True,colors_match=True,topology_match=True,
                 manifest_sha256=hashlib.sha256((rt/'manifest.json').read_bytes()).hexdigest(),model_sha256=nonce)
    Path(os.environ.get('P12_BLENDER_AUDIT',here/'blend_check.json')).write_text(json.dumps(summary,indent=1,ensure_ascii=False)+'\n')
    print('VERIFIED',md['site'],len(full),'objects',len(tested),'edits',worst,'m')
run()
