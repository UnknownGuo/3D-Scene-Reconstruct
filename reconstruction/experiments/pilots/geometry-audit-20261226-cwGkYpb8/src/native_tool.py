"""Open a private Blender copy, detach shared 01 roof data from radio, append
inspection views, then in a fresh Blender invocation audit the actual file."""
import os,sys,json,hashlib,bpy,numpy as np
from pathlib import Path
from mathutils import Matrix
def need(flag,msg):
    if not flag:raise ValueError(str(msg))
root=Path.cwd();spec=json.loads((root/'layout.json').read_text())
sc=bpy.context.scene;obj=bpy.data.objects
def dump(name,record):
    (root/name).write_text(json.dumps(record,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
def get(o):
    m=o.data
    v=np.empty((len(m.vertices),3),'f');m.vertices.foreach_get('co',v.reshape(-1))
    f=np.empty((len(m.polygons),3),'i');need(f.size==len(m.loops),'nontriangular face')
    m.loops.foreach_get('vertex_index',f.reshape(-1))
    idx=np.empty(len(f),'i');m.polygons.foreach_get('material_index',idx)
    return v,f,idx
def h(o):
    a=hashlib.sha256()
    for x in [*get(o),np.array(o.matrix_world,dtype='d')]:a.update(x.tobytes())
    for m in o.data.materials:a.update((m.name if m else '-').encode())
    for v in sorted([a.name for a in o.data.attributes if a.name.startswith('auto_')]):
        d=o.data.attributes[v].data;x=np.empty(len(d),'i')
        try:d.foreach_get('value',x)
        except (RuntimeError,TypeError):x=np.array([int(p.value)for p in d],'i')
        a.update(v.encode());a.update(x.tobytes())
    return a.hexdigest()
def signatures():return {o.name:h(o)for o in sc.objects if o.type=='MESH'}
def layers():return {v.name:sorted(o.name for o in v.objects if o.type=='MESH')for v in sc.view_layers}
def paint(name,col):
    m=bpy.data.materials.new(name);m.use_nodes=True
    rgba=tuple(float(int(col[i:i+2],16)/255.)**2.2 for i in (0,2,4))+(1.,)
    m.diffuse_color=rgba
    for node in m.node_tree.nodes:
        if node.type=='BSDF_PRINCIPLED':
            node.inputs['Base Color'].default_value=rgba;node.inputs['Roughness'].default_value=.83
    return m
def evaluate_layers():
    # A hidden collection can still have an identity matrix_world immediately
    # after opening. Resolve all object transforms before either side is hashed.
    for vl in sc.view_layers:
        bpy.context.window.view_layer=vl;vl.update()
    bpy.context.window.view_layer=sc.view_layers[0];bpy.context.view_layer.update()
def make():
    evaluate_layers()
    before=layers();hashes=signatures();original=list(before)
    need(len(original)==spec['original_layers'],'wrong file or previous views')
    need(set(before[original[1]])==set(spec['radio']),'unexpected radio membership')
    for name in spec['added_layers']:sc.view_layers.new(name)
    made={}
    def collection(mask,role):
        key=(tuple(sorted(mask)),role)
        if key in made:return made[key]
        co=bpy.data.collections.new('复核 · '+role+' · '+','.join(str(q+1)for q in key[0]))
        sc.collection.children.link(co);co['dev_mask']=list(key[0])
        made[key]=co
        return co
    # Original identifiers, coordinates, metadata, and radio membership remain
    # bitwise unchanged. The new display copy has its own editable mesh data.
    for u,name in spec['display_copies'].items():
        src=obj[u];need(u in before[original[0]]and u in before[original[1]],'missing common roof')
        for c in list(src.users_collection):c.objects.unlink(src)
        other=[i for i,l in enumerate(original)if i>0 and u in before[l]]
        collection(other,'原电磁屋面').objects.link(src)
        dst=src.copy();dst.data=src.data.copy();dst.name=name;dst.data.name=name
        for key,val in dict(uid=name,group=name,em_eligible=False,variant='display',copy_of=u).items():dst[key]=val
        collection([0],'独立浏览屋面').objects.link(dst)
    mats=[paint('实验 · '+label,hexcode) for label,hexcode in [('屋段','4E989F'),('侧壁','CABFAD'),('凸块','DA8C37'),('顶窗','B7DDE2'),('待核','9A7388'),('立柱','9E927E')]]
    with np.load(root/'changes.npz')as a:
        for u,r in spec['created'].items():
            need(u not in obj,'duplicate new UID '+u)
            v,f,tag=[np.ascontiguousarray(a[u+'_'+x])for x in ['v','f','id']]
            m=bpy.data.meshes.new(u)
            m.vertices.add(len(v));m.vertices.foreach_set('co',v.ravel())
            m.loops.add(f.size);m.loops.foreach_set('vertex_index',f.ravel())
            m.polygons.add(len(f));m.polygons.foreach_set('loop_start',np.arange(0,f.size,3,dtype='i'))
            m.update(calc_edges=True)
            for mt in mats:m.materials.append(mt)
            colors=np.zeros(len(f),'i')
            if r['role']=='wall':colors[:]=1
            if r['role']=='column':colors[:]=5
            if r['role']=='roof':
                colors[tag==900]=1
                colors[(tag>=1000)&(tag<5000)]=2
                colors[(tag>=5000)&(tag<20000)]=3
            if r['component']=='service':colors[:]=2
            if r['source']=='placeholder':colors[:]=4
            m.polygons.foreach_set('material_index',colors)
            m.polygons.foreach_set('use_smooth',np.zeros(len(f),bool))
            m.attributes.new('auto_segment','INT','FACE').data.foreach_set('value',tag)
            m.update();o=obj.new(u,m)
            for key in ['role','source','parent_id','component','evidence','basis']:o[key]=r[key]
            for key,val in dict(uid=u,group=u,cls='building',site=spec['site'],em_eligible=False,status='development',variant='candidate').items():o[key]=val
            collection(r['mask'],'候选 '+r['role']).objects.link(o)
            if r['role']=='roof' or r['role']=='column':
                for t in np.unique(tag):
                    if t in (900,901,20001):continue
                    top=np.unique(f[tag==t]);label='附属物' if t>=1000 or r['component']=='service' else '屋段'
                    if len(top):o.vertex_groups.new(name=label+'_%05d'%t).add(top.tolist(),1.,'REPLACE')
            need(o.data.users==1 and not m.validate(verbose=False,clean_customdata=False),'invalid serialized candidate')
    for j,(name,uids)in enumerate(spec['added_layers'].items(),len(original)):
        col=collection([j],'场景复用')
        for u in uids:
            if u not in spec['created']:col.objects.link(obj[u])
        for o in list(sc.objects):
            if o.type in ('CAMERA','LIGHT'):col.objects.link(o)
    for j,vl in enumerate(sc.view_layers):
        for lc in vl.layer_collection.children:
            mask=lc.collection.get('dev_mask')
            if mask is not None:lc.exclude=j not in list(mask)
            elif j>=len(original):lc.exclude=True
        vl.use=(j==0)
    bpy.context.window.view_layer=sc.view_layers[0]
    bpy.context.view_layer.update()
    expected=dict(before)
    expected[original[0]]=sorted(spec['display_copies'].get(u,u)for u in before[original[0]])
    expected.update({k:sorted(v)for k,v in spec['added_layers'].items()})
    need(layers()==expected,'unexpected visibility after build')
    sc['checkpoint']=spec['stage'];sc['acceptance']='private development diagnostics only'
    sc['scene_ledger']='layout.json'
    note=bpy.data.texts.new('00 本轮说明')
    note.write(spec['note'])
    dump('expected.json',dict(hashes=hashes,layers=expected,original=original))
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(root/'development.blend'),check_existing=False,compress=True,relative_remap=False)
    print('CREATED',spec['site'],len(hashes),len(spec['display_copies']),len(spec['created']),flush=True)
def reopen():
    evaluate_layers()
    control=json.loads((root/'expected.json').read_text())
    current=signatures();mem=layers()
    need(mem==control['layers'],'post-reopen masks')
    for u,d in control['hashes'].items():need(current[u]==d,('unexpected change',u))
    em=mem[control['original'][1]];need(set(spec['radio'])==set(em),'02 membership')
    for k,q in spec['display_copies'].items():
        need(current[k]==current[q]and obj[k].data!=obj[q].data and not obj[q]['em_eligible'],'shared display data')
    edits=[];native={}
    for u in [*spec['display_copies'].values(),*spec['created']]:
        o=obj[u];v,f,mt=get(o)
        need(o.data.users==1 and u not in em and not o['em_eligible'],('not isolated',u))
        if u in spec['created']:
            need(np.array_equal(np.array(o.matrix_world),np.eye(4)),'unexpected transform')
            tag=np.empty(len(f),'i')
            o.data.attributes['auto_segment'].data.foreach_get('value',tag)
            native.update({u+'_v':v,u+'_f':f,u+'_id':tag})
        if o['role']not in ['roof','column'] or not len(v):continue
        # Reversible local edit of a segment or one vertex in this process only.
        g=next(iter(o.vertex_groups),None)
        idx=[j.index for j in o.data.vertices if any(s.group==g.index for s in j.groups)]if g else [int(v[:,2].argmax())]
        need(len(idx)>0,'no handle')
        sample=v.copy();sample[idx,2]+=.075
        o.data.vertices.foreach_set('co',sample.ravel());o.data.update()
        need(np.array_equal(get(o)[0],sample)and h(o)!=current[u],('edit ineffective',u))
        if o.get('copy_of'):need(h(obj[o['copy_of']])==current[o['copy_of']],'radio was edited')
        o.data.vertices.foreach_set('co',v.ravel());o.data.update()
        need(current[u]==h(o),('rollback failed',u))
        edits.append(dict(uid=u,n=len(idx),handle=g.name if g else 'vertex',restored=True))
    need(signatures()==current and mem==layers(),'post-rollback mismatch')
    need(not bpy.data.libraries,'external library dependency')
    np.savez_compressed(root/'native.npz',**native)
    dump('native.json',dict(original_unchanged=len(control['hashes']),layers=mem,radio_objects=len(em),radio_buffers_unchanged=True,
         independent_roofs=len(spec['display_copies']),changes=len(spec['created']),edits=edits,restored=True,
         model_sha256=hashlib.sha256((root/'development.blend').read_bytes()).hexdigest()))
    print('RESTORED',spec['site'],len(edits),'isolated display',len(spec['display_copies']),'radio',len(em),flush=True)
if __name__=='__main__':
    if sys.argv[-1]=='build':make()
    elif sys.argv[-1]=='read':reopen()
    else:raise ValueError('mode')
