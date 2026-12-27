"""CPU-only object identity, geometry, and material interchange. No solvers."""
from pathlib import Path
import os,sys,json,hashlib,numpy as np,importlib.metadata
os.environ['CUDA_VISIBLE_DEVICES']=''
import mitsuba as mi
mi.set_variant('llvm_ad_mono_polarized')
import drjit as dr
dr.set_thread_count(2)
import sionna.rt as rt
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(p):
    r=json.loads((p/'manifest.json').read_text())
    assert digest(p/'scene.xml')==r['file_hash'] and digest(p/'geometry.npz')==r['geometry_hash']
    scene=rt.load_scene(str(p/'scene.xml'),merge_shapes=False)
    assert not scene.transmitters and not scene.receivers
    assert set(scene.objects)==set(r['objects'])
    t=0
    with np.load(p/'geometry.npz')as arr:
        for uid,q in r['objects'].items():
            o=scene.objects[uid];mesh=o.mi_mesh
            v=np.asarray(mesh.vertex_positions_buffer()).reshape(-1,3)
            f=np.asarray(mesh.faces_buffer()).reshape(-1,3)
            assert np.array_equal(v,arr[uid+'_v']) and np.array_equal(f,arr[uid+'_f']),uid
            assert mesh.vertex_count()==q['vertices']and mesh.face_count()==q['triangles']
            assert np.allclose([list(mesh.bbox().min),list(mesh.bbox().max)],q['bounds'],atol=.000025,rtol=0)
            assert o.radio_material.name==q['material_proxy']and digest(p/q['file'])==q['sha256']
            t+=len(f)
    ack=dict(sionna=importlib.metadata.version('sionna-rt'),mitsuba=mi.__version__,objects=len(scene.objects),triangles=t,merged=False,
              exact_positions=True,exact_faces=True,materials='proxy names matched, unknown physical material',unmeasured=r['unmeasured'],solver_calls=0,tx=0,rx=0)
    (p/'load_check.json').write_text(json.dumps(ack,indent=1)+'\n');print('SIONNA_RELOAD_OK',p.name,len(scene.objects),t,flush=True)
if __name__=='__main__':
    for d in sys.argv[1:]:verify(Path(d).resolve())
