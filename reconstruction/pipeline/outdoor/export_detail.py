"""Independent native Blender asset. Closed editable mesh, packed artwork, no auto-run."""
import sys,json,hashlib,math
import bpy,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def switch(scene,name):
    col=bpy.data.collections.new(name);scene.collection.children.link(col)
    return col
def create(root,out,record,key,src,collection,center,textured,tag):
    data=np.load(src/'mesh.npz')
    meta=read(src/'body.json')
    assert meta['mesh']==sha(src/'mesh.npz')
    v=data['v']-center;f=data['f']
    mesh=bpy.data.meshes.new(key+'_editable')
    mesh.from_pydata(v.tolist(),[],f.tolist());mesh.update()
    assert not mesh.validate(verbose=False)
    obj=bpy.data.objects.new(key,mesh);collection.objects.link(obj)
    obj.location=Vector(center)
    obj['source_id']=record['id'];obj['source_sha256']=meta['mesh']
    obj['source_type']=tag;obj['roof_profile']=meta['name']
    obj['provenance']=json.dumps(meta['details'],ensure_ascii=False)
    obj['area_m2']=float(record['area']);obj['status']='研究样件 · 非测绘真值'
    polys=np.array([p.normal[:] for p in mesh.polygons]);z=polys[:,2]
    for label,sel in [('Roof · 屋面',z>.12),('Facade · 外墙',abs(z)<=.12),('Underside · 檐底与底面',z<-.12)]:
        if sel.any():obj.vertex_groups.new(name=label).add(np.unique(f[sel]).tolist(),1.,'REPLACE')
    for index,coords in enumerate(meta['details'].get('panel_xyz',[]),1):
        pts=np.array(coords)-center
        dist=np.linalg.norm(pts[:,None]-v[None,:,:],axis=2)
        assert dist.min(1).max()<1.e-4
        ids=np.argmin(dist,1)
        assert len(np.unique(ids))==4
        obj.vertex_groups.new(name=f'Panel {index:02} · 窗面').add(ids.tolist(),1.,'REPLACE')
        obj['Panel %02d'%index]=json.dumps(meta['details']['panels'][index-1],ensure_ascii=False)
    mesh.calc_loop_triangles()
    geo=bpy.data.materials.new(key+'_neutral');geo.diffuse_color=(.52,.50,.44,1) if textured else (.69,.045,.035,1)
    mesh.materials.append(geo)
    if textured and meta['texture']:
        assert sha(src/'atlas.png')==meta['texture']
        image=bpy.data.images.load(str(src/'atlas.png'),check_existing=False)
        image.name='Survey RGB · '+record['id'];image.pack()
        image.filepath='//packed/'+image.name+'.png'
        mat=bpy.data.materials.new(key+'_photographs');mat.use_nodes=True
        nt=mat.node_tree;bs=nt.nodes.get('Principled BSDF')
        tex=nt.nodes.new('ShaderNodeTexImage');tex.image=image;tex.location=(-460,280)
        tex.interpolation='Linear';tex.extension='EXTEND'
        nt.links.new(tex.outputs['Color'],bs.inputs['Base Color']);bs.inputs['Roughness'].default_value=.88
        nt.nodes.active=tex;tex.select=True
        mesh.materials.append(mat)
        uv=data['uv'].copy();visible=np.isfinite(uv).all((1,2));uv[~visible]=0.
        uv/=np.array(list(image.size));uv[:,:,1]=1.-uv[:,:,1]
        assert np.isfinite(uv).all() and min(image.size)>0 and uv.min()>=-.001 and uv.max()<=1.001
        layer=mesh.uv_layers.new(name='Projection')
        layer.data.foreach_set('uv',np.ascontiguousarray(uv,dtype='f').ravel())
        mesh.polygons.foreach_set('material_index',np.ascontiguousarray(visible,dtype='i'))
        assert len(mesh.loops)==len(f)*3
        mesh.update()
    return obj
def make(root,out):
    recipe=read(out/'decision.json');name=recipe['id']
    rec=next(o for o in read(root/'assembly/inventory.json') if o['id']==name)
    center=np.r_[rec['center'],rec['bottom']]
    ctx=bpy.context
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx.preferences.filepaths.save_version=0
    scene=ctx.scene
    scene.name=root.parent.name+' · '+name+' · 精修'
    scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1.
    scene.view_settings.view_transform='Standard'
    scene['status']='建筑精修样件 · 非全场景精模';scene['id']=name
    scene['appearance']='米灰色面没有足够直接观测。纹理由已注册建模照重投影，未使用留出照片。'
    scene['method']='本地视觉模型，受限屋面和立面工具，同机位重绘并回退'
    scene['local_to_flight_translation_m']=list(np.array(read(root/'geometry/extent.json')['bounds'])[[0,2]].astype(float))+[0.]
    scene['projection_json']=json.dumps(read(root/'alignment.json')['projection'])
    scene['axis']='X east | Y north | Z up | m'
    scene['input_manifest']=read(root/'source.json')['digest']
    scene['source_coarse_sha256']=sha(root/'assembly/Scene.blend')
    scene['agent_decision_sha256']=sha(out/'decision.json')
    scene['atlas_views']=json.dumps(recipe.get('atlas_views',[]))
    col=switch(scene,'01  精修建筑 · 建模照')
    coarse=switch(scene,'02  原始粗模 · 同位置')
    obj=create(root,out,rec,name+' · 精修',out/'final',col,center,True,'refined')
    old=create(root,out,rec,name+' · 粗模',out/'initial',coarse,center,False,'coarse')
    ctx.view_layer.update()
    coarse.hide_viewport=True;coarse.hide_render=True
    ctx.view_layer.update()
    ctx.view_layer.objects.active=obj;obj.select_set(True)
    az,el=np.radians(recipe['angle'])
    q=Quaternion((0,0,1),float(az))@Quaternion((1,0,0),float(np.pi/2-el))
    coords=np.array([list(obj.matrix_world@Vector(v)) for v in obj.bound_box])
    axes=np.array(q.to_matrix());proj=coords@axes;size=np.ptp(proj,0)
    ctr=(proj.min(0)+proj.max(0))*.5@axes.T
    for ar in ctx.screen.areas:
        if ar.type=='VIEW_3D':
            sp=ar.spaces.active;rv=sp.region_3d
            sp.clip_start=.01;sp.clip_end=3000;sp.lens=50
            rv.view_distance=max(size[0],1.74*size[1])*.73;rv.view_location=Vector(ctr);rv.view_rotation=q;rv.view_perspective='ORTHO'
            sp.overlay.show_overlays=False;sp.shading.type='SOLID';sh=sp.shading;sh.light='FLAT';sh.color_type='TEXTURE'
            sh.background_type='VIEWPORT';sh.background_color=(.91,.935,.95)
            sh.show_object_outline=False;sh.show_cavity=False;sh.show_shadows=False;sh.show_specular_highlight=False
        if ar.type=='OUTLINER':
            sp=ar.spaces.active
            if hasattr(sp,'show_restrict_column_viewport'):sp.show_restrict_column_viewport=True
    scene.world=bpy.data.worlds.new('Softbox');scene.world.color=(.78,.8,.82)
    scene.render.engine='BLENDER_WORKBENCH'
    scene.display.shading.color_type='TEXTURE';scene.display.shading.light='FLAT'
    scene.render.resolution_x=1440;scene.render.resolution_y=1060;scene.render.resolution_percentage=100
    cd=bpy.data.cameras.new('建筑样件视角');cd.type='ORTHO';cd.ortho_scale=max(size[0],size[1]*1.36)*1.14
    cd.clip_end=4000.;cam=bpy.data.objects.new(cd.name,cd);scene.collection.objects.link(cam)
    cam.rotation_mode='QUATERNION';cam.rotation_quaternion=q;cam.location=Vector(ctr)+q@Vector((0,0,max(50.,float(np.linalg.norm(size))*1.6)))
    scene.camera=cam
    ctx.view_layer.update()
    outpath=out/'Building.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(outpath),compress=True,check_existing=False)
    verify(outpath,recipe,out)
def verify(file,recipe,out):
    digest=sha(file)
    bpy.ops.wm.open_mainfile(filepath=str(file),load_ui=True)
    C=bpy.context;C.view_layer.update()
    assert not bpy.data.libraries and not bpy.data.texts and C.scene.camera is not None
    assert C.scene.unit_settings.system=='METRIC' and C.scene.unit_settings.scale_length==1.
    meshes=[o for o in C.scene.objects if o.type=='MESH']
    assert len(meshes)==2
    obj=next(o for o in meshes if o['source_type']=='refined');backup=next(o for o in meshes if o['source_type']=='coarse')
    assert obj.visible_get() and not backup.visible_get()
    assert np.allclose(np.array(obj.location),np.array(backup.location))
    # Force a dependency-graph update with the backup visible before reading its evaluated transform.
    backup.users_collection[0].hide_viewport=False;C.view_layer.update()
    old=np.array(backup.matrix_world);name=obj.name;other=backup.name
    assert np.allclose(old,obj.matrix_world,atol=.0001)
    backup.users_collection[0].hide_viewport=True;C.view_layer.update()
    me=obj.data
    actual=np.array([list(obj.matrix_world@v.co) for v in me.vertices])
    target=np.load(out/'final/mesh.npz')
    assert np.allclose(actual,target['v'],atol=.00019,rtol=0)
    assert np.array_equal(np.array([p.vertices[:] for p in me.polygons]),target['f'])
    assert np.isfinite(actual).all() and min(p.area for p in me.polygons)>1.e-8
    packs=[im for im in bpy.data.images if im.type=='IMAGE' and im.packed_file]
    if read(out/'final/body.json')['texture']:
        assert len(packs)==1 and len(me.uv_layers)==1
        coords=np.array([p.uv[:] for p in me.uv_layers[0].data]).reshape(-1,3,2)
        uv=target['uv'];visible=np.isfinite(uv).all((1,2))
        assert visible.any() and np.isfinite(coords).all()
        assert np.allclose(coords[visible]*[1,-1]+[0,1],uv[visible]/np.array(packs[0].size),atol=.000005)
        assert np.array_equal(np.array([p.material_index for p in me.polygons]),visible.astype(int))
    expected=read(out/'final/body.json')['details'].get('panel_xyz',[])
    groups=[g for g in obj.vertex_groups if g.name.startswith('Panel ')]
    assert len(groups)==len(expected)
    for g,vertices in zip(groups,expected):
        vi=[p.index for p in me.vertices if g.index in {x.group for x in p.groups}]
        assert len(vi)==4 and np.linalg.norm(actual[vi,None]-np.array(vertices)[None],axis=2).min(1).max()<.0002
    data=dict(name=name,panels=len(expected),site=C.scene.name,sha256=digest,faces=len(me.polygons),vertices=len(actual),packed=[list(im.size) for im in packs],dimensions=np.ptp(actual,axis=0).tolist(),standalone=True)
    change=np.array([.25,-.15,.12])
    C.preferences.filepaths.save_version=0
    obj.location=np.array(obj.location)+change
    C.view_layer.update();tmp=out/'edit-test.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp),compress=True,check_existing=False)
    bpy.ops.wm.open_mainfile(filepath=str(tmp),load_ui=True);C.view_layer.update()
    assert not bpy.data.objects[other].visible_get()
    bpy.data.objects[other].users_collection[0].hide_viewport=False;C.view_layer.update()
    assert np.allclose(bpy.data.objects[other].matrix_world,old,atol=.00001)
    assert np.allclose(np.array(bpy.data.objects[name].location),old[:3,3]+change,atol=.0001)
    assert digest==sha(file)
    data.update(edit_reopen=True,original_preserved=True)
    (out/'asset-check.json').write_text(json.dumps(data,indent=1,ensure_ascii=False));print('checked',data)
args=sys.argv[sys.argv.index('--')+1:]
make(*map(Path,args))
