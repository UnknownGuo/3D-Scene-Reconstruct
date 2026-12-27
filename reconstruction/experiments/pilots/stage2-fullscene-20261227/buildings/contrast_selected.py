"""Build an optional material-split sibling of the welded RT package.
Usage: python contrast.py specification.json ../rt_split
Each address is an existing entity ID. Roof and wall materials must differ and be documented.
Adapted from the existing contrast exporter to bind reviewed source triangle IDs. It never edits rt/.
"""
from pathlib import Path
import shutil,sys,json,hashlib
import numpy as np
if __package__:
    from .rtmodel import readmesh,derive,storemesh,emit_xml,validate_xml,FACETS,digest,stats_of_area
else:
    from rtmodel import readmesh,derive,storemesh,emit_xml,validate_xml,FACETS,digest,stats_of_area
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,o):p.write_text(json.dumps(o,indent=1,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def require(a,x):
    if not a:raise ValueError(x)
def split(spec,dest,source=None):
    src=Path(source or Path(__file__).resolve().parent).resolve();dest=Path(dest).resolve()
    require(dest!=src and not dest.is_relative_to(src)and not dest.exists(),'use a new sibling directory')
    md=json.loads((src/'manifest.json').read_bytes());m=json.loads((src/'materials.json').read_bytes())
    require(md['mode']=='welded'and spec,'expected a welded source and a non-empty assignment')
    exposure=set()
    for obj,q in spec.items():
        e=md['entities'][obj]
        require(e['children']==[obj]and e['kind']=='building','only welded buildings can be split')
        require(q['roof']in m['materials']and q['wall']in m['materials']and q['roof']!=q['wall'],'material contrast required')
        require(isinstance(q.get('evidence'),str)and q['evidence'].strip(),'document the material assignment')
        require(q.get('confidence')in ('identified','test_hypothesis'),'explicit confidence required')
        exposure.add(q['confidence'])
    tmp=dest.with_name('.'+dest.name+'.writing')
    require(not tmp.exists(),'pending variant exists')
    tmp.mkdir(parents=True);(tmp/'meshes').mkdir()
    for name in ('geo.py','scene_tools.py','rtmodel.py','contrast.py','geo_transform.json','materials.json'):
        shutil.copyfile(src/name,tmp/name)
    for optional in ('__init__.py','audit.json'):
        if (src/optional).is_file():shutil.copyfile(src/optional,tmp/optional)
    shutil.copytree(src/'topology',tmp/'topology')
    allfacets=np.memmap(src/'faces.bin',dtype=FACETS,mode='r')
    shapes=[];start=0;ledger={};origins={}
    with (tmp/'faces.bin').open('wb')as w:
        for s in md['objects']:
            key=s['id'];labels=allfacets[s['face_start']:s['face_start']+s['faces']]
            require(digest(labels)==s['face_labels_sha256'],'label mismatch')
            if key not in spec:
                shutil.copyfile(src/s['mesh'],tmp/s['mesh']);s['face_start']=start
                labels.tofile(w);start+=len(labels);shapes.append(s);continue
            e=md['entities'][key];q=spec[key];v,f=readmesh(src/s['mesh'])
            require(digest(f)==s['tri_sha256']and digest(v)==s['xyz_sha256'],'parent mismatch')
            roles=md['roles']
            allowed=np.isin(labels['role'],[roles.index(n) for n in ('roof','arch')])
            selected=np.asarray(q.pop('selected_faces'), dtype='i8')
            require(len(selected)>0 and selected.min()>=0 and selected.max()<len(labels)
                    and len(selected)==len(np.unique(selected)) and allowed[selected].all(), key+' bad reviewed roof selector')
            roof=np.zeros(len(labels),dtype=bool)
            roof[selected]=True
            require(roof.any() and not roof.all(),key+' has no surface partition')
            e['children']=[];e['edge_diffraction']=True;e['assignment']=q;e['primary']='multi'
            e['source_welded_mesh']=s['xyz_sha256'];e['source_welded_triangles']=s['tri_sha256']
            e['solid_scope']='welded parent only. Split sheets deliberately expose the material seam.'
            for role,ix in [('roof',roof),('wall',~roof)]:
                indices=np.flatnonzero(ix);vv,ff,used=derive(v,f,indices)
                new=key+'__'+role
                require(new not in md['entities']and np.array_equal(used[ff],f[indices]),'partition changed face positions or IDs')
                e['children'].append(new)
                path='meshes/'+new+'.ply'
                st=storemesh(tmp/path,vv,ff);area=stats_of_area(vv,ff);a=labels[ix].copy()
                a['material']=md['material_names'].index(q[role])
                ev=md['source_labels'];info=dict(faces=dict(zip(ev,np.bincount(a['evidence'],minlength=len(ev)).tolist())),
                  area_fraction=dict(zip(ev,(np.bincount(a['evidence'],weights=area,minlength=len(ev))/area.sum()).tolist())))
                r=dict(s,**st,id=new,shape_id='mesh-'+new,material=q[role],radio_material='field_'+q[role],mesh=path,face_start=start,
                  surface_m2=float(area.sum()),bbox_m=[vv.min(0).tolist(),vv.max(0).tolist()],evidence=info,edge_diffraction=True,face_labels_sha256=digest(a))
                shapes.append(r);a.tofile(w);start+=len(a)
                ledger[new+'_vertex']=used;ledger[new+'_face']=indices.astype('<i4')
            origins[key]=dict(shape_ids=e['children'],edge_diffraction=True,materials=q)
    require(start==md['face_count']and len(shapes)==len(md['objects'])+len(spec),'partition loss')
    np.savez(tmp/'topology/split_membership.npz',**ledger)
    md.update(mode='material_split',material_interpretation='modeling_photo class; electromagnetic constants are uncalibrated engineering proxies; __wall is the unchanged material remainder',objects=shapes,object_count=len(shapes),face_hash=sha(tmp/'faces.bin'),face_count=start,
        solver_options=dict(diffraction=True,edge_diffraction=True),split_entities=origins,
        parent_manifest_sha256=sha(src/'manifest.json'),split_membership_sha256=sha(tmp/'topology/split_membership.npz'),
        free_edge_note='Sionna RT 2.2 uses one global solver switch. Use scene_tools.scoped_mask for a one-interaction diagnostic limited to the assigned buildings. Do not treat unrelated material boundaries as eligible free edges.')
    if 'test_hypothesis'in exposure:md['export_scope']='test_hypothesis'
    emit_xml(tmp,shapes,m);validate_xml(tmp,shapes)
    save(tmp/'manifest.json',md);save(tmp/'load_options.json',dict(xml='scene.xml',merge_shapes=False,solver=md['solver_options'],objects=origins))
    (tmp/'README.md').write_text('''# 分材对照包

本目录是独立变体。默认焊接版保留在原目录。强反差材料记录在 manifest.json 的 split_entities 中。两张子网格合起来恢复原闭合建筑。
运行 python scene_tools.py 检查导入。使用 scene_tools.solver_options() 取得求解器配置。
Sionna RT 2.2 的 edge_diffraction 对整次调用生效。研究未拆分建筑时仍用焊接版与其默认配置。仅对选定建筑做单次相互作用验证时，可在分材版分别关、开此选项，用 scoped_mask 对有补偿的路径限域。
''',encoding='utf8')
    tmp.replace(dest)
    return md
if __name__=='__main__':
    r=split(json.loads(Path(sys.argv[1]).read_text(encoding='utf8')),sys.argv[2])
    print('Added explicit material seams',list(r['split_entities']),'objects',r['object_count'])
