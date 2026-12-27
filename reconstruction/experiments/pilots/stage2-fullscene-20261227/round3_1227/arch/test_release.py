"""Execute inside an already-open D5. The before-only run is the red control."""
import bpy, json, runpy, hashlib, os, numpy as np
from pathlib import Path
from collections import Counter, defaultdict
D=Path(__file__).resolve().parent
s=bpy.context.scene
site=s['site']
R=Path('assembled_d5')/site
md=json.loads((R/'rt/manifest.json').read_text())
bases={o.name:o for o in s.objects if o.get('kind')=='building' and o.get('source_role')==0}
assert set(bases)=={k['id'] for k in json.loads((R/'proof.json').read_text())['buildings']}
def array(rows,col,n=1,dt=np.int32):
 x=np.empty(len(rows)*n,dt);rows.foreach_get(col,x);return x

def fields(m):
 return [array(m.attributes[k].data,'value') for k in ('surface_role','region_id','source_code','radio_class')]

def snapshot(o):
 m=o.data; out=hashlib.sha256()
 for a in [array(m.vertices,'co',3,np.float32),array(m.loops,'vertex_index'),array(m.edges,'vertices',2),np.asarray(o.matrix_world),*fields(m)[:3]]:out.update(a.tobytes())
 return out.hexdigest()

def check_caps():
 islands=[];tint=[];roles=set(md['roles'].index(k)for k in ('roof','arch','skylight'))
 for name,o in bases.items():
  m=o.data;role,group,source,radio=fields(m);idx=array(m.polygons,'material_index');adj=defaultdict(list);edges={}
  for i,(u,v,z) in enumerate(array(m.loops,'vertex_index').reshape(-1,3).tolist()):
   for edge in ((u,v),(v,z),(z,u)):
    key=tuple(sorted(edge));k=edges.setdefault(key,i)
    if k!=i:adj[i].append(k);adj[k].append(i)
  col=[tuple(a.diffuse_color)for a in m.materials]
  for i in np.where(np.isin(role,list(roles)))[0]:
   if any(role[j]==role[i] and radio[j]==radio[i] for j in adj[i]):continue
   islands.append([name,int(i),int(group[i]),m.polygons[i].area])
   if len(adj[i])==3 and all(radio[j]==radio[i]for j in adj[i]) and all(col[idx[i]]!=col[idx[j]]for j in adj[i]):tint.append((name,int(i)))
 return islands,tint
before,spots=check_caps(); print('D5',site,len(bases),len(before),len(spots),flush=True)
prior={k:snapshot(o)for k,o in bases.items()}
def other_state():
    # Mesh payload and object binding check: no editing neighbouring entities.
    cache={};objects={}
    for o in s.objects:
        if o.get('kind')=='building' or o.name.startswith(('R3_','EV_R3_')):continue
        meshname=None
        if o.type=='MESH':
            m=o.data;meshname=m.name
            if meshname not in cache:
                h=hashlib.sha256()
                for domain,key,components,dt in [(m.vertices,'co',3,np.float32),(m.loops,'vertex_index',1,np.int32),(m.polygons,'material_index',1,np.int32)]:
                    h.update(array(domain,key,components,dt).tobytes())
                for name in ('region_id','source_code','surface_role','radio_class'):
                    if name in m.attributes:h.update(array(m.attributes[name].data,'value').tobytes())
                cache[meshname]=h.hexdigest()
        objects[o.name]=(meshname,o.get('stable_id'),o.get('kind'),tuple(o.location),tuple(o.scale),tuple(o.rotation_euler),tuple(x.name for x in o.material_slots))
    return cache,objects
outside=other_state()
base_assign=json.loads((Path('arch5')/site/'patch.json').read_text())
def inspect_roster():
    extras=defaultdict(list)
    for x in base_assign['extras']:
        a=s.objects[x['id']];assert a.parent.name==x['parent'] and a['geom_source']=='inferred' and a['kind']==x['kind']
        extras[x['parent']].append(x['kind'])
    records={}
    for key,o in sorted(bases.items()):
        role,group,source,radio=fields(o.data);mapping=np.full(len(role),-1,'i4')
        for x in base_assign['assignments']:
            if x['id']!=key:continue
            assert np.all(mapping[x['faces']]==-1)
            mapping[x['faces']]=md['material_names'].index(x['material'])
        assert np.array_equal(radio,mapping),('D5 vs actual arch5',key)
        rr=json.loads(Path('arch/out',site,'buildings',key+'.json').read_text());seg={}
        for r in rr['segments']:
            take=(role==md['roles'].index(r['role']))&(group==r['group']);vals=np.unique(radio[take]);assert len(vals)==1
            assert int(take.sum())==r['face_count']
            mat=md['material_names'][vals[0]]
            seg[r['role']+'/'+str(r['group'])]=[mat,int(take.sum()),r['area_m2'],r.get('reason') if mat==r['applied'] else 'D5 physical5 backing',r.get('shared_samples',0),r.get('detail','')]
        assert sum(x[1]for x in seg.values())==len(radio)
        records[key]=dict(faces=len(role),segments=seg,prior=rr['prior'].get('category'),extras=extras[key],rejected=[a['reason']for a in rr['rejected']])
    return records
roster=inspect_roster()
script=D/'apply.py'
receipt=runpy.run_path(str(script))['apply'](site) if script.is_file() else {}
json.dumps(receipt,allow_nan=False)
after,remaining=check_caps()
assert not remaining,('isolated roof-tone triangle among like-material neighbours',remaining)
assert not set((k,i) for k,i,g,a in after)-set((k,i) for k,i,g,a in before)
for k,o in bases.items():
 assert prior[k]==snapshot(o) and o.data==s.objects['EV_'+k].data
 assert np.array_equal(np.asarray(o.data['evidence_slots'])[array(o.data.polygons,'material_index')],fields(o.data)[2])
print('GREEN',site,len(after),len(remaining),flush=True)

plan=json.loads((D/'approved'/(site+'.json')).read_text()) if (D/'approved'/(site+'.json')).is_file() else {'extras':[], 'changes':[]}
if site=='b_block':
    assert len(plan['extras'])+len(plan['withheld'])==39
    assert all(x['id'] not in s.objects for x in plan['withheld']),'unfit geometry should be withheld'
    assert len(receipt.get('withheld',[]))==len(plan['withheld'])
    assert any(x['id']=='B014' and x['group']==2 for x in plan['changes'])
    b=s.objects['B014'];rs,gr,src,rf=fields(b.data)
    assert set(np.flatnonzero(rf==md['material_names'].index('glass')))==set(np.flatnonzero((rs==1)&(gr==2)))
assert receipt['buildings']==len(bases)
assert all(x['id'] not in s.objects for x in plan['withheld'])
assert set(r['id'] for r in plan['extras'])=={o.name for o in s.objects if o.name.startswith('R3_')}
assert len(receipt['extras'])==len(plan['extras'])
for part in plan['extras']:
    o=s.objects[part['id']];q=s.objects['EV_'+part['id']];m=o.data
    assert m==q.data and m.users==2 and o.parent==s.objects[part['parent']] and q.parent==s.objects['EV_'+part['parent']]
    assert o['geom_source']==q['geom_source']=='inferred' and o['stable_id']==q['stable_id']==part['id']
    assert o['kind']==part['kind'] and o['physical_material']==part['material']
    assert len(q.modifiers)==1 and q.modifiers[0].node_group==bpy.data.node_groups['R2 · 来源分层开关']
    assert np.array_equal(array(m.loops,'vertex_index').reshape(-1,3),part['f'])
    for a in [o,q]:
        world=np.asarray(a.matrix_world);vv=array(m.vertices,'co',3,np.float32).reshape(-1,3)@world[:3,:3].T+world[:3,3]
        assert np.max(abs(vv-part['v']))<.0001
    assert all(p.area>0 for p in m.polygons)
    e=Counter(tuple(sorted(x))for p in m.polygons for x in p.edge_keys)
    assert max(e.values())==2 and list(e.values()).count(1)==4
    assert np.all(fields(m)[2]==1) and np.all(fields(m)[3]==md['material_names'].index(part['material']))
    assert q.material_slots[0].link=='OBJECT' and 'inferred' in q.material_slots[0].name
    assert o.active_material.get('radio_material')=='field_'+part['material']
for k,o in bases.items():
    m=o.data;role,group,src,radio=fields(m);idx=array(m.polygons,'material_index')
    slots=np.array([md['material_names'].index(a['radio_material'][6:]) for a in m.materials]);assert np.array_equal(slots[idx],radio)
    ev=s.objects['EV_'+k]
    assert all(x.link=='OBJECT' and md['source_labels'][code] in x.name for x,code in zip(ev.material_slots,m['evidence_slots'],strict=True))
    for step in plan['changes']:
        if step['id']!=k:continue
        which=np.flatnonzero((role==md['roles'].index(step['role']))&(group==step['group']))
        assert which.tolist()==step['faces'] and np.all(radio[which]==md['material_names'].index(step['material']))
    assert json.loads(o['material_regions'])==Counter(md['material_names'][a] for a in radio)
print('VERIFIED',site,len(plan['extras']),len(plan['changes']),flush=True)

assert other_state()==outside,'non-architectural object or geometry changed'
proof=json.loads((R/'proof.json').read_text())
assert len(before)==sum(x['roof_islands_after']['single_triangles']for x in proof['buildings'])
facet_hash=runpy.run_path(str(script))['facet_sha']
for key,o in bases.items():
    m=o.data;radio=fields(m)[3]
    roster[key]['after']=dict(Counter(md['material_names'][v]for v in radio))
    assert facet_hash(m)==m['face_labels_sha256']
for key,i,group,a in before:
    assert any(r['id']==key and i in r['faces'] for r in receipt['finish'])
    assert not any(t['id']==key and i in t['faces'] for t in plan['changes'])
info=dict(receipt=receipt,site=site,buildings=roster,roof_islands=before,roof_after=after,visual_before=spots,visual_after=remaining,
          unaffected_meshes=len(outside[0]),unaffected_objects=len(outside[1]),sha=hashlib.sha256(script.read_bytes()).hexdigest())
# Separate save/reopen regression, not part of apply().
if os.getenv('R3_COLD'):
    out=D/os.environ['R3_COLD'];out.mkdir(exist_ok=True)
    cold=out/(site+'.blend'); assert not cold.exists()
    # D5 inactive layers initially have unevaluated world matrices. Compare evaluated against evaluated.
    for layer in s.view_layers:layer.update()
    checks={o.name:(snapshot(o),tuple(array(o.data.polygons,'material_index')),o.get('physical_material'),o.get('geom_source'),tuple(x.name for x in o.material_slots))for o in s.objects if o.get('kind')=='building' or o.name.startswith(('R3_','EV_R3_'))}
    bpy.ops.wm.save_as_mainfile(filepath=str(cold),compress=True,copy=True,relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=str(cold),load_ui=False,use_scripts=False)
    s=bpy.context.scene
    for layer in s.view_layers:layer.update()
    for name,value in checks.items():
        o=s.objects[name]
        assert value==(snapshot(o),tuple(array(o.data.polygons,'material_index')),o.get('physical_material'),o.get('geom_source'),tuple(x.name for x in o.material_slots)),('cold',name)
    info['cold_verified']=len(checks)
    print('COLD',site,len(checks),flush=True)
(D/('release_'+site+'.json')).write_text(json.dumps(info,sort_keys=True,ensure_ascii=False,allow_nan=False))