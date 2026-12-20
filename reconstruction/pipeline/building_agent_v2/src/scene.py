"""Object-independent Blender I/O for the building agent. No detail generation.

Only Blender's own Python runtime (including its NumPy) is needed.
Blender -b --factory-startup -t 2 -Y --python-exit-code 11 -P scene.py --
    init INPUT_DIR OUTPUT_DIR
    audit INPUT_DIR CANDIDATE_BLEND OUTPUT_DIR
    assemble INPUT_DIR CANDIDATE_BLEND SCENE_BLEND OUTPUT_DIR

A successful audit says the editable container and spatial guards passed. It
does not certify the reconstruction from imagery, materials or simulation.
"""
import bpy
import bmesh
from mathutils import Matrix, Vector
from pathlib import Path
import sys, os, json, hashlib, math, traceback
import numpy as np

REF = 'ReferenceBody'
IDENTITY = np.eye(4)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for piece in iter(lambda: f.read(1024*1024), b''):
            h.update(piece)
    return h.hexdigest()


def bounds(points):
    return np.array([points.min(axis=0), points.max(axis=0)])


def binding(asset):
    payload = {k:asset.get(k) for k in ('id','scene','vertices','faces','bounds','coarse_sha256')}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_asset(folder):
    a = json.loads((folder/'asset.json').read_text())
    need(isinstance(a['id'],str) and a['id'].strip(), 'Expected a nonempty object id')
    need(a.get('units','m')=='m', 'Expected original scene coordinates in metres')
    v = np.asarray(a['vertices'],dtype=float)
    need(v.ndim==2 and v.shape[1]==3 and len(v)>=4 and np.isfinite(v).all(),
         'Invalid source vertices')
    need(np.asarray(a['bounds']).shape==(2,3) and np.allclose(bounds(v),a['bounds'],atol=1e-4,rtol=0),
         'asset.json bounds differ from the original mesh')
    need((np.ptp(v,axis=0)>0).all(), 'Degenerate original volume')
    need(a['faces'] and all(len(f)>=3 and len(set(f))==len(f) and
        all(type(j)==int and 0<=j<len(v) for j in f) for f in a['faces']), 'Invalid source faces')
    return a


def mesh_points(mesh, matrix):
    v = np.empty((len(mesh.vertices),3),np.float32)
    mesh.vertices.foreach_get('co',v.ravel())
    m = np.asarray(matrix)
    return v @ m[:3,:3].T + m[:3,3]


def world(obj):
    return mesh_points(obj.data,obj.matrix_world)


def verify_body(ob, asset, original_scene=False):
    need(ob.type=='MESH', f'{ob.name} must be a mesh')
    need(len(ob.data.vertices)==len(asset['vertices']) and
         [list(p.vertices) for p in ob.data.polygons]==asset['faces'],
         f'{ob.name}: immutable face/vertex ordering changed. Restore it from the input.')
    delta = np.linalg.norm(world(ob)-np.asarray(asset['vertices']),axis=1)
    limit = max(2.e-5, np.max(np.abs(asset['bounds']))*2.e-7) if original_scene else 1.e-6
    if not original_scene:
        # Blender stores coordinates as float32. Compare against that exact encoding.
        expected = np.asarray(asset['vertices'],np.float32).astype(float)
        drift = np.max(abs(world(ob)-expected))
        need(drift<=limit, f'{ob.name}: vertex changed by {drift:.7g} m. Restore original vertices.')
    else:
        need(delta.max()<=limit, f'Original scene mesh disagrees with asset.json by {delta.max():.7g} m')
    return float(delta.max())


def reopen(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=True, use_scripts=False)
    bpy.context.view_layer.update()
    return bpy.context.scene


def save(path):
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), check_existing=False, compress=True,
                               relative_remap=False)
    need(path.is_file(), 'Blender failed to write output')


def initialize(asset,out,report):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.unit_settings.system='METRIC'
    scene.unit_settings.scale_length=1.
    scene['asset_id']=asset['id']
    scene['input_scene']=str(asset.get('scene',''))
    scene['geometry_binding']=binding(asset)
    scene['coordinates']='Original scene-local metric coordinates. No recentering.'
    ref=bpy.data.collections.new('Reference')
    scene.collection.children.link(ref)
    scene.collection.children.link(bpy.data.collections.new('Inferred'))
    mesh=bpy.data.meshes.new(REF)
    mesh.from_pydata(asset['vertices'],[],asset['faces'])
    mesh.update()
    need(not mesh.validate(verbose=False), 'Original geometry requires repair before initialization')
    ob=bpy.data.objects.new(REF,mesh)
    ref.objects.link(ob)
    ob['role']='reference'
    ob['source']='reference'
    ob['asset_id']=asset['id']
    ob['geometry_binding']=binding(asset)
    ob.lock_location=ob.lock_rotation=ob.lock_scale=(True,True,True)
    bpy.context.view_layer.objects.active=ob
    ob.select_set(True)
    bpy.context.view_layer.update()
    box=np.asarray(asset['bounds'])
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                sp=area.spaces.active
                sp.region_3d.view_location=Vector(box.mean(axis=0))
                sp.region_3d.view_distance=float(np.linalg.norm(box[1]-box[0]))*1.25
                sp.clip_end=max(sp.clip_end, float(np.linalg.norm(box[1]-box[0]))*8)
    path=out/'base.blend'
    save(path)
    reopened=reopen(path)
    need(len(reopened.objects)==1,'Unexpected initialization content')
    report.update(base_sha256=sha(path), object_count=1,
                  reference_max_drift_m=verify_body(reopened.objects[REF],asset))


def validate_file(scene):
    need(len(bpy.data.scenes)==1,'Save one building scene only')
    need(not bpy.data.libraries, 'Linked libraries found. Make all data local.')
    need(not bpy.data.texts, 'Remove embedded Python/text blocks before delivery')
    need(not bpy.utils.blend_paths(absolute=False,packed=False),
         'External files found. Pack all image data or remove external dependencies.')
    need(scene.unit_settings.system=='METRIC' and abs(scene.unit_settings.scale_length-1.)<1.e-7,
         'Restore metric units and scale_length=1')
    for group in [bpy.data.objects,bpy.data.materials,bpy.data.node_groups,bpy.data.meshes,
                  bpy.data.curves,bpy.data.scenes,bpy.data.shape_keys,bpy.data.worlds]:
        for item in group:
            for block in (item,getattr(item,'node_tree',None)):
                ad=getattr(block,'animation_data',None)
                need(not ad or not ad.drivers, f'Remove drivers on {item.name}')


def under_inferred(scene):
    names=set()
    def walk(col,marked):
        marked=marked or 'inferred' in col.name.lower() or '推断' in col.name
        if marked:names.add(col.name)
        for sub in col.children:walk(sub,marked)
    walk(scene.collection,False)
    return names


def check_reference(scene,asset,report):
    need(scene.get('geometry_binding')==binding(asset) and scene.get('asset_id')==asset['id'],
         'The initial scene binding was lost. Reopen base.blend before editing.')
    ob=scene.objects.get(REF)
    need(ob and ob.get('role')=='reference' and ob.get('geometry_binding')==binding(asset)
         and ob.get('asset_id')==asset['id'] and ob.get('source')=='reference',
         'Keep the original ReferenceBody and its provenance fields')
    need(not ob.parent and not ob.modifiers and not ob.constraints and not ob.data.shape_keys
         and not ob.animation_data and not ob.data.animation_data,
         'ReferenceBody must have no parent, modifiers, constraints, shape keys or animation')
    need(np.allclose(ob.matrix_world,IDENTITY,atol=1.e-7,rtol=0) and all(ob.lock_location)
         and all(ob.lock_rotation) and all(ob.lock_scale), 'ReferenceBody transform or locks changed')
    report['reference_max_drift_m']=verify_body(ob,asset)
    return ob


def guard_limits(box):
    span=box[1]-box[0]
    short=min(span[:2])
    xy=max(1.5,.1*short)
    return dict(min_xy_iou=.8,max_center_shift_m=min(1.,short*.1),
                max_base_z_delta_m=.15,max_height_delta_m=max(1.,span[2]*.15),
                min_xyz=(box[0]-[xy,xy,.15]).tolist(),
                max_xyz=(box[1]+[xy,xy,max(2.,span[2]*.25)]).tolist())


def footprint(tri,lo,cell,n=192):
    """Rasterize projected triangles on a common square-pixel grid, with holes."""
    xy=(tri[:,:,:2]-lo)/cell
    u=xy[:,1]-xy[:,0]
    v=xy[:,2]-xy[:,0]
    det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    mask=np.zeros((n,n),bool)
    bbox0=np.maximum(0,np.floor(xy.min(1)).astype(int))
    bbox1=np.minimum(n,np.ceil(xy.max(1)).astype(int))
    for k in np.flatnonzero(abs(det)>1.e-10):
        x0,y0=bbox0[k]
        x1,y1=bbox1[k]
        if x1<=x0 or y1<=y0:continue
        x=np.arange(x0,x1)+.5-xy[k,0,0]
        y=(np.arange(y0,y1)+.5-xy[k,0,1])[:,None]
        s=(x*v[k,1]-y*v[k,0])/det[k]
        t=(y*u[k,0]-x*u[k,1])/det[k]
        mask[y0:y1,x0:x1]|=(s>=-1.e-8)&(t>=-1.e-8)&(s+t<=1.+1.e-8)
    return mask


def compare_footprint(reference,candidate,limits,report):
    old,new=[tri.reshape(-1,3) for tri in (reference,candidate)]
    low=np.minimum(old.min(0),new.min(0))[:2]
    high=np.maximum(old.max(0),new.max(0))[:2]
    cell=(high-low)/192.
    a,b=[footprint(t,low,cell) for t in (reference,candidate)]
    need(a.any() and b.any(), 'Replacement must have a visible XY footprint')
    centers=[np.argwhere(v).mean(0)[::-1]*cell for v in [a,b]]
    x0,x1=[bounds(x[x[:,2] <= x[:,2].min()+.15])[:,:2] for x in (old,new)]
    # A single low spike on a floating body must not stand in for its base.
    delta=float(np.max(abs(x1-x0)))
    d=dict(xy_iou=float((a&b).sum()/(a|b).sum()), grid=[192,192], grid_spacing_m=cell.tolist(),
           horizontal_center_delta_m=float(np.linalg.norm(centers[1]-centers[0])),
           base_z_delta_m=float(abs(old[:,2].min()-new[:,2].min())),
           height_delta_m=float(abs(np.ptp(old[:,2])-np.ptp(new[:,2]))),
           base_extent_delta_m=delta)
    report['replacement']=d
    for actual,target in [('xy_iou','min_xy_iou'),('horizontal_center_delta_m','max_center_shift_m'),
                          ('base_z_delta_m','max_base_z_delta_m'),('height_delta_m','max_height_delta_m'),
                          ('base_extent_delta_m','max_center_shift_m')]:
        if d[actual]<limits[target] if target.startswith('min') else d[actual]>limits[target]+2.e-5:
            report['errors'].append(f'Replacement {actual}={d[actual]:.5g} violates {target}={limits[target]:.5g}')


def inspect_part(ob,graph,limits,report,replacement):
    need(not ob.library and not ob.hide_select, f'{ob.name}: make the object local and selectable')
    matrix=np.array(ob.matrix_world)
    need(np.isfinite(matrix).all() and abs(np.linalg.det(matrix[:3,:3]))>1.e-12,
         f'{ob.name}: non-finite or singular transform')
    need(ob.instance_type=='NONE',f'{ob.name}: realize instanced collections as editable objects')
    if ob.type=='EMPTY':
        return dict(vertices=0,triangles=0)
    need(ob.type in ('MESH','CURVE','SURFACE','FONT'),
         f'{ob.name}: convert {ob.type} to an editable mesh or curve')
    if ob.type=='MESH':
        raw=ob.data.copy()
        try:
            need(not raw.validate(verbose=False,clean_customdata=False),
                 f'{ob.name}: invalid topology. Resolve duplicate faces and corrupt indices.')
        finally:bpy.data.meshes.remove(raw)
    ev=ob.evaluated_get(graph)
    mesh=ev.to_mesh()
    try:
        need(mesh and len(mesh.polygons), f'{ob.name}: no evaluated faces. Add thickness or convert to mesh.')
        pts=mesh_points(mesh,ev.matrix_world)
        need(np.isfinite(pts).all(),f'{ob.name}: non-finite evaluated geometry')
        box=bounds(pts)
        need((box[0]>=np.array(limits['min_xyz'])-2.e-5).all() and
             (box[1]<=np.array(limits['max_xyz'])+2.e-5).all(),
             f'{ob.name}: bounds {box.round(4).tolist()} exceed guard range, check world transform')
        mesh.calc_loop_triangles()
        faces=np.empty((len(mesh.loop_triangles),3),np.int32)
        mesh.loop_triangles.foreach_get('vertices',faces.ravel())
        tri=pts[faces]
        d=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        zero=int((np.linalg.norm(d,axis=1)<=1.e-12).sum())
        need(not zero,f'{ob.name}: {zero} zero-area triangles. Remove degenerate faces.')
        bm=bmesh.new()
        try:
            bm.from_mesh(mesh)
            boundary=sum(e.is_boundary for e in bm.edges)
            wire=sum(e.is_wire for e in bm.edges)
            fan=sum(not e.is_manifold and not e.is_boundary for e in bm.edges)
            winding=sum(e.is_manifold and not e.is_contiguous for e in bm.edges)
            volume=float(bm.calc_volume(signed=True)*np.linalg.det(matrix[:3,:3]))
        finally:bm.free()
        need(not fan and not wire,f'{ob.name}: {fan} nonmanifold edges including {wire} loose edges')
        if replacement:
            need(ob.type=='MESH' and not boundary and not winding and volume>1.e-9,
                 f'{ob.name}: replacement must be a closed, outward-oriented solid mesh '
                 f'(boundary={boundary}, inconsistent={winding}, signed volume={volume:.4g})')
        elif boundary or winding:
            report['warnings'].append(f'{ob.name}: {boundary} boundary edges, {winding} inconsistent. Review sheet/solid intent.')
        desc=dict(vertices=len(pts),triangles=len(tri),bounds=box.tolist(),boundary_edges=boundary,
                  winding_conflicts=winding,closed=not boundary and not fan and not winding)
        if replacement:desc['_tri']=tri
        return desc
    finally:ev.to_mesh_clear()


def audit(asset,path,report):
    scene=reopen(path)
    report.update(candidate_sha256=sha(path),object_count=len(scene.objects),
                  detail_count=0,parts=[],warnings=[],replacement=None,
                  guards=guard_limits(np.array(asset['bounds'],float)),
                  limitations=['Comparison to input geometry only, not survey ground truth.',
                    'Does not certify inferred geometry, object contact, intersections, materials or signal paths.'])
    validate_file(scene)
    reference=check_reference(scene,asset,report)
    inferred=under_inferred(scene)
    graph=bpy.context.evaluated_depsgraph_get()
    replacements=[ob for ob in scene.objects if ob.get('role')=='replacement']
    report['mode']='replacement' if replacements else 'retained'
    if replacements:
        need(len(replacements)==1 and replacements[0].type=='MESH',
             'Provide exactly one Mesh with role=replacement')
        rep=replacements[0]
        need(rep.visible_get() and not rep.hide_render, 'Show the replacement in viewport and render')
        need(reference.hide_viewport and reference.hide_render,
             'Set ReferenceBody.hide_viewport=True and hide_render=True for replacement mode')
    else:
        need(reference.visible_get() and not reference.hide_render,
             'Hidden ReferenceBody requires an explicit visible role=replacement mesh')
    ids=set()
    reference.data.calc_loop_triangles()
    original=world(reference)[np.array([list(t.vertices) for t in reference.data.loop_triangles])]
    for ob in sorted(scene.objects,key=lambda o:o.name):
        if ob==reference or ob.type in ('CAMERA','LIGHT'):continue
        record=dict(name=ob.name,type=ob.type,role=str(ob.get('role','detail')),
                    source=str(ob.get('source','')),part_id=str(ob.get('part_id',ob.name)),
                    collections=sorted(g.name for g in ob.users_collection),visible=ob.visible_get())
        report['parts'].append(record)
        try:
            name=record['part_id']
            need(name and name not in ids, f'{ob.name}: use a unique part_id')
            ids.add(name)
            if record['source']=='inferred':
                need(record['collections'] and set(record['collections'])<=inferred,
                     f'{ob.name}: link only inside an Inferred or 推断 collection')
            elif record['source']=='observed':
                need(str(ob.get('evidence','')).strip(),f'{ob.name}: cite evidence or mark inferred')
            else:
                need(False, f'{ob.name}: set custom property source=inferred or observed')
            need(not ob.parent or ob.parent.type not in ('LIGHT','CAMERA'),
                 f'{ob.name}: do not use a non-deliverable camera or light as a parent')
            is_rep=ob in replacements
            item=inspect_part(ob,graph,report['guards'],report,is_rep)
            tri=item.pop('_tri',None)
            record.update(item)
            if is_rep:compare_footprint(original,tri,report['guards'],report)
            elif item['triangles']:report['detail_count']+=1
        except (ValueError,RuntimeError) as e:
            report['errors'].append(str(e))
    if not report['parts']:
        report['warnings'].append('Only the unchanged base is present. No detail work verified.')
    report['total_triangles']=sum(p.get('triangles',0) for p in report['parts'])+len(original)
    report['visible_detail_count']=sum(bool(p.get('triangles')) and p['visible'] and
                                       p['role']!='replacement' for p in report['parts'])
    return scene


def geo_hash(mesh):
    h=hashlib.sha256()
    for group,key,dim,dt in [(mesh.vertices,'co',3,np.float32),(mesh.loops,'vertex_index',1,np.int32),
                              (mesh.polygons,'loop_start',1,np.int32),
                              (mesh.polygons,'material_index',1,np.int32)]:
        buf=np.empty(len(group)*dim,dtype=dt)
        if len(buf):group.foreach_get(key,buf)
        h.update(buf.tobytes())
    return h.hexdigest()


def neighbors(scene,ignore):
    values={}
    cache={}
    for ob in scene.objects:
        if ob.name in ignore:continue
        data=ob.data
        if ob.type=='MESH' and data.name not in cache:cache[data.name]=geo_hash(data)
        values[ob.name]=dict(type=ob.type,uid=str(ob.get('uid','')),
            source=str(ob.get('source','')),matrix=np.array(ob.matrix_world).tolist(),
            geometry=cache[data.name] if ob.type=='MESH' else None,
            materials=[m.name if m else None for m in data.materials] if ob.type=='MESH' else None,
            collections=sorted(c.name for c in ob.users_collection),
            flags=[ob.hide_viewport,ob.hide_render,ob.hide_select])
    return values


def asset_group(scene):
    """Check the member object's world transform after native Blender append and reopen."""
    return {ob.name:(ob.type,np.array(ob.matrix_world),geo_hash(ob.data) if ob.type=='MESH' else None)
            for ob in scene.objects if ob.type not in ('CAMERA','LIGHT')}


def check_assembly(scene,host_names,original,member_map,previous,pose,target,report):
    bpy.context.view_layer.update()
    validate_file(scene)
    root=scene.objects.get(target)
    need(root and root.type=='EMPTY' and root.get('uid')==target,'Assembled group id changed')
    need(np.allclose(root.matrix_world,pose,rtol=0,atol=2.e-5),'Assembled group pose changed')
    now=neighbors(scene,{target,*member_map.values()})
    changes=[name for name in sorted(set(now)|host_names) if now.get(name)!=original.get(name)]
    report['changed_neighbors']=changes
    need(not changes, 'Unrelated objects changed: '+str(changes[:12]))
    descendants=set(root.children_recursive)
    drift=0.
    for src,dst in member_map.items():
        ob=scene.objects.get(dst)
        typ,matrix,geometry=previous[src]
        need(ob and ob.type==typ and ob in descendants, 'Missing group member: '+src)
        need(geometry is None or geo_hash(ob.data)==geometry, 'Local mesh changed during placement: '+src)
        drift=max(drift,float(np.max(np.abs(np.array(ob.matrix_world)-matrix))))
    need(drift<1.e-4, f'Assembly changed a child transform by {drift:.6g}')
    report['max_matrix_delta']=drift


def assemble(asset,candidate,source,out,report):
    audited=dict(errors=[])
    single=audit(asset,candidate,audited)
    report.update(candidate_sha256=audited['candidate_sha256'],source_sha256=sha(source),
                  mode=audited['mode'],warnings=audited['warnings'])
    if audited['errors']:
        report['errors'].extend(audited['errors'])
        return
    need(not asset.get('coarse_sha256') or report['source_sha256']==asset['coarse_sha256'],
         'Wrong original scene, coarse_sha256 mismatch')
    previous=asset_group(single)
    need(REF in previous,'Candidate lost reference mesh')
    scene=reopen(source)
    validate_file(scene)
    key=asset['id']
    hits=[ob for ob in scene.objects if ob.get('uid',ob.name)==key]
    need(len(hits)==1 and hits[0].name==key, 'Missing or ambiguous original target: '+key)
    old=hits[0]
    need(old.get('cls','building')=='building' and not old.parent and not old.children,
         'Expected independent original building without children')
    report['source_to_reference_max_m']=verify_body(old,asset,original_scene=True)
    pose=np.array(old.matrix_world)
    report['original_matrix']=pose.tolist()
    unchanged=neighbors(scene,{key})
    report['neighbor_count']=len(unchanged)
    # Append the whole candidate scene locally, keeping collection hierarchies,
    # object parenting, materials and packed images. Exclude its cameras/lights.
    with bpy.data.libraries.load(str(candidate),link=False) as (available,selected):
        need(len(available.scenes)==1,'Expected single-scene asset')
        selected.scenes=list(available.scenes)
    imported=selected.scenes[0]
    need(imported and imported!=scene,'Could not append candidate scene')
    container=bpy.data.collections.new(key+' · Model')
    for layer in old.users_collection:layer.children.link(container)
    for child in imported.collection.children:container.children.link(child)
    for ob in imported.collection.objects:container.objects.link(ob)
    for ob in list(imported.objects):
        if ob.type in ('CAMERA','LIGHT'):bpy.data.objects.remove(ob,do_unlink=True)
    # Original names may collide with neighboring objects. Track the append
    # through the unique logical name preserved in the prior candidate.
    members=list(imported.objects)
    need({o.name for o in members}==set(previous),'Object name conflict. Prefix candidate objects to avoid scene names.')
    root=bpy.data.objects.new(key+' · target group',None)
    container.objects.link(root)
    root.matrix_world=Matrix(pose.tolist())
    root.empty_display_type='PLAIN_AXES'
    root.empty_display_size=.25
    for k in old.keys():root[k]=old[k]
    root['uid']=key
    root['assembly_source_sha256']=report['candidate_sha256']
    root['assembly_reference']=REF
    root['assembly_mode']=report['mode']
    root['asset_scene']=str(asset.get('scene',''))
    bpy.context.view_layer.update()
    inv=Matrix(pose.tolist()).inverted()
    mapping={ob.name:ob.name for ob in members}
    for ob in members:
        if not ob.parent:
            ob.parent=root
            ob.matrix_parent_inverse=inv
        ob['building_id']=key
    bpy.data.scenes.remove(imported)
    bpy.data.objects.remove(old,do_unlink=True)
    root.name=key
    # Blender also records the source path on appended *local* IDs. Copy those
    # local IDs to detach the hint so even blend_paths() stays empty. Never
    # remove a library with live linked users.
    users=bpy.data.user_map()
    for lib in list(bpy.data.libraries):
        need(not users.get(lib) and not any(item.library==lib for item in users),
             'Unexpected linked users after local append')
        bpy.data.libraries.remove(lib)
    for block in list(bpy.data.user_map()):
        if block.library_weak_reference:
            original_name=block.name
            standalone=block.copy()
            block.user_remap(standalone)
            bpy.data.batch_remove(ids=[block])
            standalone.name=original_name
    bpy.context.view_layer.update()
    report.update(target_uid=key,member_count=len(mapping),members=mapping)
    check_assembly(scene,set(unchanged),unchanged,mapping,previous,pose,key,report)
    output=out/'Context.blend'
    save(output)
    check_assembly(reopen(output),set(unchanged),unchanged,mapping,previous,pose,key,report)
    need(sha(source)==report['source_sha256'] and sha(candidate)==report['candidate_sha256'],
         'Upstream model changed during assembly')
    report.update(reopened=True,context_sha256=sha(output))


def main(argv):
    operation=argv[0]
    reports={'init':'init.json','audit':'audit.json','assemble':'assembly.json'}
    need(operation in reports and len(argv)=={'init':3,'audit':4,'assemble':5}[operation],
         'Usage: init INPUT OUT | audit INPUT CANDIDATE OUT | assemble INPUT CANDIDATE SCENE OUT')
    folder,*modelpaths,out=[Path(x).resolve() for x in argv[1:]]
    out.mkdir(parents=True,exist_ok=True)
    result=out/reports[operation]
    report={'ok':False,'errors':[],'action':operation,'blender':bpy.app.version_string}
    try:
        need(operation!='assemble' or all(f!=out/'Context.blend' for f in modelpaths),
             'Write to a separate output directory')
        asset=load_asset(folder)
        report.update(id=asset['id'],scene=asset.get('scene'),binding=binding(asset))
        if operation=='init':initialize(asset,out,report)
        elif operation=='audit':audit(asset,modelpaths[0],report)
        else:assemble(asset,*modelpaths,out,report)
        report['ok']=not report['errors']
    except Exception as exc:
        report['errors'].append(type(exc).__name__+': '+str(exc))
        traceback.print_exc()
    temp=result.with_suffix('.tmp.json')
    temp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    temp.replace(result)
    print(json.dumps(dict(operation=operation,ok=report['ok'],errors=report['errors'][:3]),ensure_ascii=False))


if __name__=='__main__':
    main(sys.argv[sys.argv.index('--')+1:])
