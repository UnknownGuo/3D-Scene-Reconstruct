"""Local fixtures only. No public, private or held-out flight data used."""
import tempfile,unittest,shutil
from ingest import *
from PIL.TiffImagePlugin import IFDRational as R
from dense import estimate
class SurveyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.source=Path(self.tmp.name)/'新测区 03';self.root=self.source.parent/'model';self.source.mkdir()
    def tearDown(self):self.tmp.cleanup()
    def jpg(self,i,rot=1,gps=True,shape=(128,96),below=False):
        p=self.source/('sub %d'%(i%2))/('img-%04d.JpEg'%i);p.parent.mkdir(exist_ok=True)
        ex=Image.Exif();ex[271]='Test Make';ex[272]='Fixture 1';ex[274]=rot
        ex[34665]={36867:'2024:01:28 13:23:%02d'%i,37386:R(845,100),41989:24}
        if gps:
            ex[34853]={1:'S',2:(R(31),R(41),R(2400+i%7,100)),3:'W',4:(R(45),R(5),R(4400+i//7,100)),5:b'\x01' if below else b'\x00',6:R(14500+i,100)}
        Image.new('RGB',shape,(i,3*i,2*i)).save(p,'JPEG',exif=ex)
        return p
    def test_exif_only(self):
        r=index_one(self.jpg(1,below=True),self.source)
        self.assertFalse(r['old_ok'])
        self.assertEqual((r['make'],r['model'],r['method'],r['f35']),('Test Make','Fixture 1','EXIF',24))
        self.assertAlmostEqual(r['lat'],-(31+41/60+24.01/3600))
        self.assertAlmostEqual(r['lon'],-(45+5/60+44/3600))
        self.assertAlmostEqual(r['abs_alt'],-145.01)
    def test_unsupported_rotation(self):
        with self.assertRaisesRegex(ValueError,'orientation'):index_one(self.jpg(1,rot=6),self.source)
    def test_geotag_required(self):
        for j in range(12):self.jpg(j,gps=False)
        with self.assertRaisesRegex(ValueError,'geotags'):stage('unknownArea',self.source,self.root)
    def test_exif_assignment(self):
        for j in range(40):self.jpg(j,shape=[(160,90),(128,96)][j%2])
        src=stage('new',self.source,self.root)
        t,used=verified(self.root)
        self.assertEqual(src['digest'],t['digest'])
        self.assertEqual(set(src['resolutions']),{'128x96','160x90'})
        self.assertEqual(len(src['cameras']),2)
        self.assertEqual(len(used),38)
        self.assertEqual(t['origin']['alt'],'abs_alt')
        self.assertTrue(all(abs(r['z'])<.22 for r in used))
        self.assertEqual(sum(q['role']=='check' for q in src['files']),2)
    def test_duplicate_source(self):
        p=[self.jpg(i)for i in range(20)]
        shutil.copyfile(p[10],self.source/'duplicate.jpg')
        src=stage('region',self.source,self.root)
        self.assertEqual(src['counts']['duplicate'],1)
        self.assertEqual(src['counts']['check'],1)
        verified(self.root)
    def test_mixed_revision(self):
        for j in range(12):self.jpg(j)
        initial=stage('region',self.source,self.root)
        self.jpg(4,shape=(99,99))
        with self.assertRaisesRegex(ValueError,'modified'):verified(self.root)
        with self.assertRaisesRegex(ValueError,'input changed'):stage('region',self.source,self.root)
    def test_input_alias(self):
        for j in range(12):self.jpg(j)
        (self.source/'link.jpg').symlink_to(self.jpg(0))
        with self.assertRaisesRegex(ValueError,'linked'):stage('region',self.source,self.root)
    def test_bad_geometry(self):
        p=np.zeros((12,3));p[:,0]=np.arange(len(p),dtype=float)
        with self.assertRaisesRegex(ValueError,'degenerate'):estimate(p,p.copy())
    def test_separate_locations(self):
        for i in range(10):self.jpg(i)
        t=[index_one(p,self.source)for p in self.source.rglob('*.JpEg')]
        split(t);t[0]['lon']+=1.
        with self.assertRaisesRegex(ValueError,'geographies'):localize(t)
if __name__=='__main__':unittest.main()
