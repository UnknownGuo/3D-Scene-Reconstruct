"""Verify the actual unmerged Sionna graph against the manifest, not a proxy loader."""
from pathlib import Path
import sys,os,json,hashlib,time,importlib.metadata as im
import numpy as np
import mitsuba as mi
if mi.variant()is None:mi.set_variant('llvm_ad_mono_polarized')
import drjit as dr
dr.set_thread_count(int(os.environ.get('DRJIT_NUM_THREADS',4)))
from sionna.rt import load_scene
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(v,m):
    if not v:raise RuntimeError(m)
def run(folder,report,require_complete=True):
    folder=Path(folder).resolve()
    sys.path.insert(0,str(folder))
    import scene_tools as api
    import rtmodel as mesh
    start=time.monotonic()
    md=api.info(folder);used=md['objects'];mats=json.loads((folder/'materials.json').read_bytes())
    version=im.version('sionna-rt')
    require(version.startswith('2.2.'),'wrong runtime')
    if require_complete:require(md['export_scope']=='scene','engineering sample')
    require(md['merge_shapes']is False and len(used)==md['object_count'],'shape count')
    mesh.validate_xml(folder,used,md['scene'])
    scene=load_scene(str(folder/md['scene']),merge_shapes=False)
    elapsed=time.monotonic()-start
    print('Loaded',md['site'],len(scene.objects),len(scene.radio_materials),version,elapsed)
    require(set(scene.objects)=={a['id']for a in used},'shapes differ')
    require(set(scene.radio_materials)=={a['radio_material']for a in used},'materials differ')
    tags={};ids={};nf=0;positions=0;solids=0
    for i,a in enumerate(used):
        shape=scene.objects[a['id']];m=shape.mi_mesh
        require(m.id()==a['shape_id'] and shape.name==a['id'] and shape.radio_material.name==a['radio_material'],('object binding',a['id']))
        require(m.vertex_count()==a['vertices'] and m.face_count()==a['faces'],('counts',a['id']))
        require(not m.has_vertex_normals(),('normals',a['id']))
        v=m.vertex_positions_buffer().numpy().reshape(-1,3).astype('<f4',copy=False)
        f=m.faces_buffer().numpy().reshape(-1,3).astype('<i4',copy=False)
        require(mesh.digest(v)==a['xyz_sha256']and mesh.digest(f)==a['tri_sha256'],('solver changed indices or vertex positions',a['id']))
        require(np.array_equal([v.min(0),v.max(0)],a['bbox_m']),'bbox')
        key=a['radio_material']
        if key not in tags:
            props=mesh.frequency_params(mats,a['material'],mats['reference_frequency_hz'])
            got={k:float(getattr(shape.radio_material,k)[0])for k in props}
            require(all(np.isclose(got[k],val,rtol=2.e-6,atol=1.e-9)for k,val in props.items()),('material',key,got,props))
            tags[key]=got
        ids[a['id']]=int(shape.object_id)
        nf+=len(f);positions+=len(v);solids+=a['kind']!='terrain'
        if i and not i%500:print('checked',i,nf,flush=True)
    require(len(set(ids.values()))==len(used)and md['faces']==nf,'total geometry')
    require(md['face_hash']==sha(folder/'faces.bin'),'semantic label hash')
    # Use the standalone pair shipped with this scene; no third party CRS package.
    g=api.from_local(0,0,0,source=folder/'geo_transform.json')
    back=api.to_local(*g,source=folder/'geo_transform.json')
    require(np.linalg.norm(back)<.001,'geographic roundtrip')
    summary=dict(status='pass',scope=md['export_scope'],site=md['site'],stage=md['stage'],version=version,mitsuba=mi.__version__,variant=mi.variant(),
                 merge_shapes=False,mesh_id_count=len(ids),faces=nf,solids=solids,vertices=positions,properties=tags,load_seconds=elapsed,
                 file_sha256={f:sha(folder/f)for f in ['geo.py','geo_transform.json','materials.json','manifest.json',md['scene'],'scene_tools.py','rtmodel.py']},all_positions_bitwise=True,all_indices_bitwise=True,
                 shape_map_sha256=hashlib.sha256(json.dumps(ids,sort_keys=True).encode()).hexdigest(),seconds=time.monotonic()-start)
    report=Path(report);report.parent.mkdir(exist_ok=True,parents=True);report.write_text(json.dumps(summary,ensure_ascii=False,indent=1)+'\n')
    print('OK',md['site'],md['stage'],nf,len(ids),len(tags))
if __name__=='__main__':run(*sys.argv[1:3],require_complete='--probe'not in sys.argv)
