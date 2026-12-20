"""Exercise the public-model bridge. All generated fixtures stay in tests/."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import evidence as ev

FIX = Path(__file__).resolve().parent/'fixtures_evidence'
TOWER = 'vineyard/judge02:B002'
HALL = 'industrial/wide01:B045'


class Contract(unittest.TestCase):
    def test_target_syntax(self):
        for name in ('../x:B000','site/../batch:B001','site/:x','/tmp:B','site/batch:../','a:b/c','a/b:c:d'):
            with self.subTest(name=name),self.assertRaises(ValueError):
                ev.target_root(name)

    def test_outputs_scoped_to_jobs(self):
        for directory in [ev.BASE/'src',ev.BASE/'private',ev.BASE/'tests',ev.BASE/'tests/../src',Path('/tmp')]:
            with self.subTest(path=directory),self.assertRaises(ValueError):
                ev.directory(directory,'input')

    def test_output_redirection(self):
        FIX.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=FIX) as tmp:
            p = Path(tmp)
            (p/'evidence').symlink_to(p/'input')
            with self.assertRaises(ValueError):
                ev.directory(p,'evidence')
            (p/'contact.jpg').symlink_to(p/'untrusted')
            with self.assertRaises(ValueError):
                ev.write(p/'contact.jpg',b'')
            self.assertFalse((p/'untrusted').exists())

    def test_deny_mislabelled_duplicates(self):
        def sample(roles,name='F0.JPG'):
            rows = [dict(name='F0.JPG',role=roles[0],sha256='a'),
                    dict(name='F1.JPG',role=roles[1],sha256=roles[2])]
            digest = hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
            return ev.approved(dict(files=rows,digest=digest),dict(source=digest,images=[name]),
                               dict(images={name:'sha'}),dict(frames=[dict(name=name)]))
        self.assertEqual(list(sample(['model','check','b'])),['F0.JPG'])
        with self.assertRaises(ValueError):
            sample(['model','check','a'])
        with self.assertRaises(ValueError):
            sample(['model','check','b'],'F1.JPG')
        with self.assertRaises(ValueError):
            sample(['model','check','b'],'../F0.JPG')

    def test_projection_and_frontmost_intersection(self):
        view = dict(R=np.eye(3), K=[[80,0,33],[0,120,35],[0,0,1]],t=[-1,2,0])
        uv,z = ev.project([[1,-2,5],[2,-1,4]],view)
        np.testing.assert_allclose(uv,[[33,35],[53,65]])
        np.testing.assert_allclose(z,[5,4])
        tri = np.array([[-2,-2,4],[2,-2,4],[0,2,4.]])
        depths = ev.nearest_depth([tri*2,tri[::-1],-tri],np.zeros(3),
                                np.array([[0.,0.,1],[.1,.2,1],[2.,2.,1]]))
        np.testing.assert_allclose(depths,[4.,4.,np.inf])

    def test_obstruction_and_outside(self):
        import shapely
        xyz = np.array([[-2,-2,4],[2,-2,4],[2,2,4],[-2,2,4.]])
        tri = xyz[[[0,1,2],[0,2,3]]]
        view = dict(K=[[100,0,60],[0,100,60],[0,0,1]],R=np.eye(3),t=[0,0,0],center=[0,0,0],width=120,height=120)
        footprint = shapely.box(-2,-2,2,2)
        self.assertIsNone(ev.probe(view,xyz,tri,lambda:np.ones((120,120)),footprint))
        self.assertEqual((view['foreground_fraction'],view['depth_support']),(1.,0.))
        self.assertIsNotNone(ev.probe(view,xyz,tri,lambda:np.full((120,120),4.),footprint))
        self.assertEqual((view['foreground_fraction'],view['depth_support']),(0.,1.))
        self.assertIsNone(ev.probe(view,-xyz,-tri,lambda:self.fail('unexpected read'),footprint))
        self.assertIsNone(view['crop'])


class PublicInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FIX.mkdir(parents=True,exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=FIX)
        cls.addClassCleanup(cls.temp.cleanup)
        cls.jobs = {}
        for target in (TOWER,HALL):
            root,label = ev.target_root(target)
            job = Path(cls.temp.name)/label
            result = ev.prepare(target,job)
            cls.jobs[target]=(root,job,ev.read(Path(result['path'])))

    def test_training_only_all_registered(self):
        for target,(root,job,asset) in self.jobs.items():
            with self.subTest(target=target):
                source,whitelist,offset = ev.manifest(root)
                views = asset['views']
                self.assertEqual(set(whitelist),{v['name'] for v in views})
                self.assertEqual(len(whitelist),len(views))
                self.assertEqual(asset['contact_frames'],[v['name'] for v in views[:9]])
                self.assertEqual(asset['contact_sha256'],ev.sha(job/'input/contact.jpg'))
                self.assertEqual(asset['samples']['sha256'],ev.sha(job/'input/samples.csv'))
                self.assertEqual(set(p.name for p in (job/'input').iterdir()),
                                 {'asset.json','samples.csv','contact.jpg'})
                self.assertFalse(any(x in json.dumps(asset) for x in ('/agent/','/evaluation/','/home/')))
                self.assertTrue(all(whitelist[v['name']][0]['role']=='model' for v in views))

    def test_samples_project_back_to_native_centres(self):
        for target,(root,job,asset) in self.jobs.items():
            views={v['name']:v for v in asset['views']}
            grouped={}
            with (job/'input/samples.csv').open() as f:
                for row in csv.DictReader(f):
                    grouped.setdefault(row['frame'],[]).append([float(row[k])for k in ('x','y','z','col','row')])
            self.assertGreater(len(grouped),3)
            self.assertEqual(sum(map(len,grouped.values())),asset['samples']['count'])
            for name,rows in grouped.items():
                q=np.asarray(rows)
                uv,z=ev.project(q[:,:3],views[name])
                self.assertTrue((z>0).all())
                np.testing.assert_allclose(uv,q[:,3:]+.5,atol=.01,rtol=0.)

    def test_coarse_origin_and_mesh(self):
        for target,(root,job,asset) in self.jobs.items():
            by_id={r['id']:r for r in ev.read(root/'assembly/inventory.json')}
            rec=by_id[asset['id']]
            v=np.asarray(asset['vertices'])
            with np.load(root/'assembly/solids.npz') as data:
                np.testing.assert_allclose(v-[*rec['center'],rec['bottom']],data[rec['mesh']+'v'],atol=1e-6)
                np.testing.assert_array_equal(data[rec['mesh']+'f'],asset['faces'])
            np.testing.assert_allclose(np.stack([v.min(0),v.max(0)]),asset['bounds'])
            self.assertEqual(asset['coarse_sha256'],ev.sha(root/'assembly/Scene.blend'))

    def test_all_image_modes(self):
        for target,(root,job,asset) in self.jobs.items():
            with self.subTest(target=target):
                v=asset['views'][0]
                name=v['name']
                files={k:ev.image(target,job,name,k) for k in ('crop','depth','full','raw')}
                for k,row in files.items():
                    self.assertEqual(Path(row['path']).parent,job/'evidence')
                    with Image.open(row['path']) as im:
                        self.assertEqual(im.size,(row['width'],row['height']))
                        self.assertFalse(im.getexif())
                x,y,X,Y=v['crop']
                self.assertEqual([files['crop'][k] for k in ('width','height')],[X-x,Y-y])
                np.testing.assert_allclose(np.asarray(files['crop']['K'])[:2,2],np.asarray(v['K'])[:2,2]-[x,y])
                self.assertEqual(files['full']['K'],v['K'])
                raw=files['raw']
                self.assertEqual(raw['model'],'SIMPLE_RADIAL')
                self.assertGreater(raw['width'],v['width'])
                spec=files['depth']
                with Image.open(spec['path']) as img:
                    code=np.array(img)
                self.assertEqual(code.dtype,np.uint16)
                actual=ev.read_depth(root,name,ev.manifest(root)[1][name][2])
                good=code>0
                np.testing.assert_array_equal(good,(actual>0)&np.isfinite(actual))
                decoded=spec['max_z_m']-(code[good].astype(float)-1)*spec['step_m']
                np.testing.assert_allclose(decoded,actual[good],atol=spec['step_m']*.501,rtol=0.)

    def test_unlisted_or_invalid_requests(self):
        root,job,asset=self.jobs[TOWER]
        name=asset['views'][0]['name']
        for f in ('../'+name,'unregistered.JPG','/tmp/raw.png',name+';'):
            with self.subTest(frame=f),self.assertRaises(ValueError):
                ev.image(TOWER,job,f,'raw')
        with self.assertRaises(ValueError):
            ev.prepare(HALL,job)
        with self.assertRaises(ValueError):
            ev.image(HALL,job,name,'full')
        with self.assertRaises(ValueError):
            ev.image(TOWER,job,name,'npy')
        off=next(v['name'] for v in asset['views'] if v['crop'] is None)
        self.assertTrue(Path(ev.image(TOWER,job,off,'full')['path']).is_file())
        with self.assertRaisesRegex(ValueError,'outside'):
            ev.image(TOWER,job,off,'crop')

    def test_same_input_is_replayable(self):
        root,job,asset=self.jobs[TOWER]
        before=ev.sha(job/'input/asset.json')
        ev.prepare(TOWER,job)
        self.assertEqual(before,ev.sha(job/'input/asset.json'))
        altered=job.parent/'altered'
        shutil.copytree(job/'input',altered/'input')
        (altered/'input/samples.csv').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'input changed'):
            ev.prepare(TOWER,altered)


if __name__ == '__main__':
    FIX.mkdir(parents=True,exist_ok=True)
    unittest.main()
