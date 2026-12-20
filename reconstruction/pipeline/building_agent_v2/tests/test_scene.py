"""CPU checks for generic Blender scene interchange. Synthetic cubes only.

Run with python3 -B tests/test_scene.py. Public integration checks use only
the original mesh records and the referenced public development Scene.blend.
"""
from pathlib import Path
import os,sys,json,tempfile,hashlib,unittest,subprocess

ROOT=Path(__file__).resolve().parents[1]
FIX=ROOT/'tests/fixtures_scene'
SCRIPT=ROOT/'src/scene.py'
import shutil
BL=Path(os.environ.get("BL") or os.environ.get("RECON_BLENDER") or shutil.which("blender") or "blender").resolve()


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def make_cases(folder):
    """Exercise transforms and guards using a cube, not a site-specific building."""
    import bpy
    from mathutils import Vector
    def save(dest):
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(folder/(dest+'.blend')),compress=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.unit_settings.system='METRIC'
    origin=Vector((10.,20.,6.))
    bpy.ops.mesh.primitive_cube_add(location=origin)
    obj=bpy.context.object
    obj.name='Synthetic'
    obj['uid']=obj.name
    obj['cls']='building'
    vertices=[list(obj.matrix_world@v.co) for v in obj.data.vertices]
    faces=[list(p.vertices) for p in obj.data.polygons]
    bpy.ops.mesh.primitive_cube_add(location=(11,22,6))
    bpy.context.object.name='Nearby'
    save('host')
    asset=dict(scene='synthetic/box',id='Synthetic',units='m',vertices=vertices,
        faces=faces,bounds=[[9,19,5],[11,21,7]],coarse_sha256=digest(folder/'host.blend'))
    (folder/'asset.json').write_text(json.dumps(asset))


def variants(folder):
    import bpy
    from mathutils import Vector
    def load():
        bpy.ops.wm.open_mainfile(filepath=str(folder/'base.blend'),use_scripts=False)
        return bpy.data.objects['ReferenceBody']
    def save(dest):
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(folder/(dest+'.blend')),compress=True)
    def copy_cube(ref,collection='Inferred'):
        item=bpy.data.objects.new('Sample',ref.data.copy())
        bpy.data.collections[collection].objects.link(item)
        item['source']='inferred'
        item['part_id']='fixture'
        return item
    def body():
        ref=load()
        ref.hide_viewport=ref.hide_render=True
        ob=copy_cube(ref)
        ob['role']='replacement'
        return ob
    ref=load()
    ref.data.vertices[2].co.x+=.03
    save('drift')
    ref=load()
    ref.lock_location=(False,False,False)
    save('unlocked')
    ref=load()
    ref.hide_render=ref.hide_viewport=True
    save('absent')
    replacement=body()
    save('swap')
    replacement.location.x=.3
    save('shifted')
    replacement.location=(0,0,.3)
    save('floating')
    replacement.location=(0,0,2.1)
    save('range')
    replacement=body()
    for v in replacement.data.vertices:v.co.x=10.+(v.co.x-10.)*.68
    save('narrow')
    replacement=body()
    for v in replacement.data.vertices:
        if v.co.z>6:v.co.z+=1.25
    save('too_high')
    replacement=body()
    import bmesh
    bm=bmesh.new()
    bm.from_mesh(replacement.data)
    bm.faces.ensure_lookup_table()
    bm.faces.remove(bm.faces[0])
    bm.to_mesh(replacement.data)
    bm.free()
    save('hole')
    copy_cube(load(),'Reference')
    save('bad_group')
    item=copy_cube(load())
    item['source']='observed'
    save('uncited')
    item=copy_cube(load())
    item.location=(10000,0,0)
    save('outside')
    load()
    text=bpy.data.texts.new('rejected_text')
    text.write('fixture')
    text.use_fake_user=True
    save('text')
    load()
    im=bpy.data.images.new('external',8,8)
    im.source='FILE'
    im.filepath='//missing.png'
    im.use_fake_user=True
    save('external')
    ref=load()
    item=copy_cube(ref)
    parent=bpy.data.objects.new('Group',None)
    parent['source']='inferred'
    bpy.data.collections['Inferred'].objects.link(parent)
    item.parent=parent
    for v in item.data.vertices:v.co=(v.co-Vector((10,20,6)))*.2+Vector((10,20,7))
    mat=bpy.data.materials.new('Fixture material')
    item.data.materials.append(mat)
    im=bpy.data.images.new('packed',8,8)
    im.pack()
    node=mat.node_tree.nodes.new('ShaderNodeTexImage')
    node.image=im
    save('grouped')


def invoke(directory,script,*args):
    cmd=[str(BL),'-b','--factory-startup','--offline-mode','-t','2','-Y',
         '--python-exit-code','11','-P',str(script),'--',*map(str,args)]
    env=dict(os.environ,HOME=str(directory),TMPDIR=str(directory),OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
    result=subprocess.run(cmd,cwd=directory,env=env,text=True,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,timeout=60)
    if result.returncode:raise AssertionError(result.stdout[-2400:])


def operate(folder,action,inputs,*models):
    folder.mkdir(parents=True,exist_ok=True)
    invoke(folder,SCRIPT,action,inputs,*models,folder)
    key='assembly' if action=='assemble' else action
    return json.loads((folder/(key+'.json')).read_text())



def isolated_probe(model,output,part=None):
    """Use the same explicit read-only Blender mounts as the main agent runner."""
    model=Path(model).resolve(strict=True)
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    result=output/'probe.json'
    if result.exists():raise FileExistsError('Use a fresh output directory for probe.json')
    with tempfile.TemporaryDirectory(prefix='.edit-probe-',dir=output) as work:
        cmd=['/usr/bin/bwrap','--unshare-all','--unshare-user','--disable-userns',
             '--die-with-parent','--new-session','--cap-drop','ALL','--clearenv',
             '--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64',
             '--symlink','usr/bin','/bin','--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache',
             '--ro-bind','/etc/fonts','/etc/fonts','--dev','/dev','--proc','/proc',
             '--tmpfs','/tmp','--dir','/tmp/home','--ro-bind',str(BL.resolve().parent),'/blender',
             '--ro-bind',str(FIX/'probe_edit.py'),'/probe.py',
             '--ro-bind',str(model),'/model.blend','--bind',work,'/out','--chdir','/out']
        for k,v in [('HOME','/tmp/home'),('TMPDIR','/tmp'),('PATH','/usr/bin'),('LANG','C.UTF-8'),
                    ('PYTHONDONTWRITEBYTECODE','1'),('OPENBLAS_NUM_THREADS','1'),('OMP_NUM_THREADS','1')]:
            cmd+=['--setenv',k,v]
        cmd+=['/usr/bin/prlimit','--core=0','--nofile=1024','--fsize=268435456',
              '--as=12884901888','--cpu=160','--','/blender/blender','--background','--factory-startup',
              '--offline-mode','-noaudio','-t','2','-Y','--python-exit-code','11','-P','/probe.py',
              '--','/model.blend','/out']
        if part is not None:cmd.append(str(part))
        proc=subprocess.run(cmd,capture_output=True,stdin=subprocess.DEVNULL,timeout=90,
                            text=True,env={'PATH':'/usr/bin:/bin','LANG':'C.UTF-8'})
        f=Path(work)/'probe.json'
        if proc.returncode or f.is_symlink() or not f.is_file() or f.stat().st_size>1_000_000:
            raise RuntimeError((proc.stderr+proc.stdout)[-2300:])
        parsed=json.loads(f.read_text())
        if parsed.get('ok') and digest(model)!=parsed['sha256']:
            raise RuntimeError('File changed while checking')
        f.replace(result)
        return parsed


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FIX.mkdir(parents=True,exist_ok=True)
        tmp=tempfile.TemporaryDirectory(dir=FIX)
        cls.addClassCleanup(tmp.cleanup)
        d=cls.d=Path(tmp.name)
        invoke(d,Path(__file__),'generate',d)
        report=operate(d,'init',d)
        if not report['ok']: raise AssertionError(report)
        invoke(d,Path(__file__),'variants',d)

    def test_original_controls(self):
        r=operate(self.d/'plain','audit',self.d,self.d/'base.blend')
        self.assertTrue(r['ok'],r)
        self.assertEqual(r['detail_count'],0)
        self.assertEqual(r['object_count'],1)
        self.assertEqual(r['reference_max_drift_m'],0)

    def test_rejections(self):
        cases={'drift':'vertex changed','unlocked':'locks','absent':'Hidden',
               'shifted':'horizontal_center','floating':'base_z','range':'guard range',
               'narrow':'xy_iou','too_high':'height_delta','hole':'closed',
               'bad_group':'Inferred','uncited':'evidence','outside':'guard range',
               'text':'embedded','external':'External'}
        for name,needle in cases.items():
            with self.subTest(name=name):
                r=operate(self.d/name,'audit',self.d,self.d/(name+'.blend'))
                self.assertFalse(r['ok'],r)
                self.assertIn(needle,' '.join(r['errors']))

    def test_retained_and_replacement(self):
        for name in ['grouped','swap']:
            with self.subTest(name=name):
                model=self.d/(name+'.blend')
                r=operate(self.d/name,'audit',self.d,model)
                self.assertTrue(r['ok'],r)
                if name=='grouped':
                    self.assertEqual(r['visible_detail_count'],1)
                else:
                    self.assertEqual(r['replacement']['xy_iou'],1)
                a=operate(self.d/name,'assemble',self.d,model,self.d/'host.blend')
                self.assertTrue(a['ok'],a)
                self.assertTrue(a['reopened'])
                self.assertEqual(a['neighbor_count'],1)
                self.assertEqual(a['changed_neighbors'],[])
                self.assertEqual(a['max_matrix_delta'],0)
                self.assertEqual(a['context_sha256'],digest(self.d/name/'Context.blend'))

    def test_independent_edit_and_restore(self):
        model=self.d/'grouped.blend'
        initial=digest(model)
        r=isolated_probe(model,self.d/'edit_trial','fixture')
        self.assertTrue(r['ok'],r)
        self.assertEqual(r['name'],'Sample')
        self.assertEqual(r['max_unrelated_transform_delta'],0)
        self.assertEqual(r['candidate_count'],1)
        self.assertEqual(initial,digest(model))
        self.assertTrue(r['reopened_copy'] and r['restored'])
        r=isolated_probe(self.d/'base.blend',self.d/'empty_trial')
        self.assertFalse(r['ok'])
        self.assertIn('leaf detail',' '.join(r['errors']))

    def test_wrong_or_unsafe_source(self):
        r=operate(self.d/'wrong','assemble',self.d,self.d/'swap.blend',self.d/'base.blend')
        self.assertFalse(r['ok'])
        self.assertIn('coarse_sha256',' '.join(r['errors']))
        self.assertFalse((self.d/'wrong/Context.blend').exists())
        r=operate(self.d/'invalid','assemble',self.d,self.d/'outside.blend',self.d/'host.blend')
        self.assertFalse(r['ok'])
        self.assertFalse((self.d/'invalid/Context.blend').exists())

    def test_public_unchanged_source(self):
        for sample in ['tower','hall']:
            with self.subTest(sample=sample):
                data=FIX/sample/'input'
                asset=json.loads((data/'asset.json').read_text())
                dest=self.d/sample
                scene=Path(os.environ.get('BA_JOBS', ROOT.parent/'outdoor/jobs')).resolve()/asset['scene']/'assembly/Scene.blend'
                self.assertTrue(operate(dest,'init',data)['ok'])
                audit=operate(dest,'audit',data,dest/'base.blend')
                self.assertTrue(audit['ok'],audit)
                before=digest(scene)
                a=operate(dest,'assemble',data,dest/'base.blend',scene)
                self.assertTrue(a['ok'],a)
                self.assertGreater(a['neighbor_count'],0)
                self.assertEqual(a['changed_neighbors'],[])
                self.assertEqual(before,digest(scene))
                self.assertLess(a['source_to_reference_max_m'],.0001)


if __name__=='__main__':
    if sys.argv[1:2]==['probe']:
        if len(sys.argv) not in (4,5):
            raise SystemExit('python3 -B tests/test_scene.py probe CANDIDATE_BLEND OUTPUT_DIR [PART_ID_OR_NAME]')
        r=isolated_probe(*sys.argv[2:])
        print(json.dumps(r,ensure_ascii=False))
        raise SystemExit(0 if r['ok'] else 1)
    if '--' in sys.argv:
        method,folder=sys.argv[sys.argv.index('--')+1:]
        (make_cases if method=='generate' else variants)(Path(folder))
    else:unittest.main()
