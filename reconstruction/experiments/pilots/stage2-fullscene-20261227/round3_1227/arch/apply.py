"""Round 3 building overlay. Operates on an open D5; no save, exit, or cwd change."""
import json, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parent

def field(m,key):
    a=np.empty(len(m.polygons),'i4'); m.attributes[key].data.foreach_get('value',a);return a

def get(m):
    a=np.empty(len(m.loops),'i4'); m.loops.foreach_get('vertex_index',a)
    indices=np.empty(len(m.polygons),'i4');m.polygons.foreach_get('material_index',indices)
    return a.reshape(len(m.polygons),3),indices

def caps(obj,roles,materials):
    # A region can have disconnected patches. An exposed cap bounded entirely by
    # like-material walls/base has no material edge. Remove only the artificial
    # roof-tier finish; never delete triangles, overwrite roles or relabel RF.
    m=obj.data; f,idx=get(m);radio=field(m,'radio_class');role=field(m,'surface_role')
    group=field(m,'region_id');source=field(m,'source_code');adj=defaultdict(list);owner={}
    for i,(a,b,c) in enumerate(f.tolist()):
        for x,y in ((a,b),(b,c),(c,a)):
            edge=(min(x,y),max(x,y));k=owner.setdefault(edge,i)
            if k!=i:adj[i].append(k);adj[k].append(i)
    allowed={roles.index('wall'),roles.index('base')};changes=[]
    pending=set(np.flatnonzero((role==roles.index('roof'))&(radio==materials.index('concrete'))).tolist())
    while pending:
        start=min(pending);patch=[start];pending.remove(start);rim=set()
        for i in patch:
            for j in adj[i]:
                if role[j]==role[i] and group[j]==group[i]:
                    if j in pending:pending.remove(j);patch.append(j)
                else:rim.add(j)
        if not rim or any(len(adj[i])!=3 for i in patch):continue
        if any(role[j] not in allowed or radio[j]!=radio[start] for j in rim):continue
        # A whole disconnected, sub-2 m² cap (existing D5 transition scale), not
        # the other components of its named group. No size-dependent RF claim.
        area=sum(m.polygons[i].area for i in patch)
        if area>=2:continue
        choices={int(source[j]):int(idx[j]) for j in sorted(rim)}
        for i in patch:
            if source[i] not in choices:
                choices[int(source[i])]=next((k for k,v in enumerate(m.materials) if v.get('radio_material')=='field_concrete' and v.get('evidence_code')==source[i] and not v.name.startswith('屋面')),None)
        if any(choices[source[i]] is None for i in patch):raise ValueError('missing evidence-matched finish '+obj.name)
        before=idx[patch].tolist();after=[choices[source[i]] for i in patch]
        if before==after:continue
        idx[patch]=after
        changes.append(dict(id=obj.name,group=int(group[start]),faces=patch,area_m2=area,prior=before,slots=after,neighbours=sorted(rim)))
    if changes:
        m.polygons.foreach_set('material_index',idx);m.update()
        m['r3_continuous_finish']=json.dumps(changes,separators=(',',':'))
    return changes


def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def facet_sha(m):
    # rtmodel.FACETS packed dtype in parent triangle order
    a=np.empty(len(m.polygons),dtype=[('group','<i4'),('evidence','u1'),('role','u1'),('material','u1')])
    for name,k in zip(a.dtype.names,('region_id','source_code','surface_role','radio_class')):a[name]=field(m,k)
    return digest(a)

def palette(name,source):
    import bpy
    # Use D5's actual visual + radio material, not a class-name-only proxy.
    candidates=[v for v in bpy.data.materials if v.get('radio_material')=='field_'+name and v.get('display_only')]
    if not candidates:raise ValueError('no D5 palette: '+name)
    for v in candidates:
        if v.get('evidence_code')==source:return v
    a=candidates[0].copy();a.name=f'R3 · {name} · {source}';a['evidence_code']=source
    return a

def bind(shell,ev,items,md):
    import bpy
    m=shell.data;idx=get(m)[1];radio=field(m,'radio_class');src=field(m,'source_code')
    codes=list(m['evidence_slots']);names=md['material_names']
    for x in items:
        faces=x['faces'];mat=x['material'];radio[faces]=names.index(mat)
        for code in np.unique(src[faces]).tolist():
            selection=np.asarray(faces)[src[faces]==code];v=palette(mat,code)
            slot=m.materials.find(v.name)
            if slot<0:
                slot=len(m.materials);m.materials.append(v);codes.append(code)
                link=ev.material_slots[slot];link.link='OBJECT';link.material=bpy.data.materials[f"来源 {code} · {md['source_labels'][code]}"]
            idx[selection]=slot
    m['evidence_slots']=codes;m.attributes['radio_class'].data.foreach_set('value',radio)
    m.polygons.foreach_set('material_index',idx);m.update();m['face_labels_sha256']=facet_sha(m)
    regions=Counter(names[k] for k in radio)
    for o in (shell,ev):
        o['material_regions']=json.dumps(regions,sort_keys=True);o['physical_material']='multi' if len(regions)>1 else next(iter(regions))
        o['material_evidence']='inferred; D5 + R3 arch plan';o['r3_material_delta']=json.dumps(items,sort_keys=True)

def insert(s,x,md):
    import bpy
    from mathutils import Matrix
    tag=x['id'];kind=x['kind'];ev=x['evidence'];mat=x['material']
    v=np.asarray(x['v']);f=np.asarray(x['f'],'i4');origin=np.round((v.max(0)+v.min(0))/2)
    m=bpy.data.meshes.new(tag);m.from_pydata((v-origin).tolist(),[],x['f']);m.update()
    for name,value in [('region_id',1),('source_code',1),('surface_role',md['roles'].index(kind) if kind in md['roles'] else 0),('radio_class',md['material_names'].index(mat))]:
        field_attr=m.attributes.new(name,'INT','FACE');field_attr.data.foreach_set('value',np.full(len(f),value,'i4'))
    m.materials.append(palette(mat,1));m['evidence_slots']=[1];m['face_labels_sha256']=facet_sha(m)
    if not np.array_equal(get(m)[0],f):raise ValueError('face order')
    for domain,prefix in [(0,''),(3,'EV_')]:
        key=f'{domain:02d} · inferred / {kind}';group=s.collection.children[domain];coll=group.children.get(key)
        if coll is None:coll=bpy.data.collections.new(key);group.children.link(coll)
        o=bpy.data.objects.new(prefix+tag,m);coll.objects.link(o)
        o.parent=s.objects[prefix+x['parent']];o.matrix_parent_inverse=o.parent.matrix_world.inverted();o.matrix_world=Matrix.Translation(origin.tolist())
        meta=dict(stable_id=tag,entity_id=tag,kind=kind,source_role=domain,geom_source='inferred',physical_material=mat,
                  binding_source='inferred',version='R3',origin_sha=hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest(),
                  radio_scope='same',surface_class=ev['surface_class'],inference=json.dumps(ev,sort_keys=True))
        for k,value in meta.items():o[k]=value
        if domain:
            o.material_slots[0].link='OBJECT';o.material_slots[0].material=bpy.data.materials['来源 1 · inferred']
            o.modifiers.new('R2 provenance','NODES').node_group=bpy.data.node_groups['R2 · 来源分层开关']
    return dict(id=tag,kind=kind,parent=x['parent'],faces=len(f),source='inferred',material=mat,
                area_m2=ev['width_m']*ev['height_m'],group=ev['group'],separation_deg=ev['separation_deg'])

def apply(site):
    import bpy
    s=bpy.context.scene
    if site!=s.get('site') or Path(site).name!=site:raise ValueError('wrong site')
    d=ROOT.parents[1]/'round2'/'assembled_d5'/site
    md=json.loads((d/'rt/manifest.json').read_text());planpath=ROOT/'approved'/(site+'.json');plan=json.loads(planpath.read_text())
    if plan['site']!=site or hashlib.sha256((d/'display.json').read_bytes()).hexdigest()!=plan['display_sha']:raise ValueError('stale D5')
    shells={o.name:o for o in s.objects if o.get('kind')=='building' and o.get('source_role')==0}
    if set(shells)!=set(plan['buildings']):raise ValueError('roster drift')
    pending=defaultdict(list);extras=[];fixed=[]
    for k,o in sorted(shells.items()):
        ledger=plan['buildings'][k];m=o.data
        if facet_sha(m)!=m.get('face_labels_sha256'):raise ValueError('label drift '+k)
        if s.objects['EV_'+k].data!=m or digest(get(m)[0])!=ledger['tri']:raise ValueError('unpaired or reindexed shell '+k)
        v=np.empty(len(m.vertices)*3,'f4');m.vertices.foreach_get('co',v);w=np.asarray(o.matrix_world)
        if digest(np.asarray(v.reshape(-1,3)@w[:3,:3].T+w[:3,3],'<f4'))!=ledger['xyz']:raise ValueError('geometry drift '+k)
    for x in plan['changes']:
        k=x['id'];m=shells[k].data;role=md['roles'].index(x['role']);which=(field(m,'surface_role')==role)&(field(m,'region_id')==x['group'])
        if np.flatnonzero(which).tolist()!=x['faces'] or np.any(field(m,'radio_class')[which]!=md['material_names'].index('concrete')):raise ValueError('semantic split or override '+k)
        pending[k].append(x)
    if any(prefix+x['id'] in bpy.data.objects for x in plan['extras'] for prefix in ('','EV_')):raise ValueError('duplicate part')
    for k,o in sorted(shells.items()):
        if pending[k]:bind(o,s.objects['EV_'+k],pending[k],md)
        fixed.extend(caps(o,md['roles'],md['material_names']))
    # The inactive evidence layer can have identity world matrices immediately
    # after loading a .blend. Evaluate both parents BEFORE taking their inverse.
    if plan['extras']:
        for layer in s.view_layers:layer.update()
    for x in plan['extras']:extras.append(insert(s,x,md))
    if extras:
        for layer in s.view_layers:layer.update()
    return dict(site=site,buildings=len(shells),finish=fixed,extras=extras,withheld=plan['withheld'],changes=plan['changes'],hints=plan['hints'],
                plan=str(planpath),plan_sha256=hashlib.sha256(planpath.read_bytes()).hexdigest(),source='inferred')