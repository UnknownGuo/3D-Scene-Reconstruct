from pathlib import Path
from collections import Counter
import numpy as np, json,sys,hashlib,unittest,itertools
R=Path(__file__).resolve().parents[1];D=R.parent/'round2';sites=sys.argv[1:]
if __name__=="__main__":sys.argv[1:]=[]
def stamp(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
def signed(v,f):
 a,b,c=(v[f[:,i],:2].astype('f8')for i in range(3));x,y=(b-a).T;u,w=(c-a).T;return x*w-y*u
class Land(unittest.TestCase):
 def test_real(self):
  self.assertTrue(sites)
  for s in sites:
   with self.subTest(site=s):
    root=D/'ground_d/out'/s;raw=np.load(root/'Terrain.npz');src=raw['v'].astype('f4');f=raw['f'];meta=json.loads((D/'assembled_d5'/s/'rt/manifest.json').read_text());q=np.load(root/'review.npz');water=raw['mat']==meta['material_names'].index('water');k=q['parent_triangle']//2;lock=q['locked'].ravel();guard=k<lock.size;guard[guard]=lock[k[guard]]
    z=R/'motion'/s/'interp.npz';self.assertTrue(z.is_file(),'missing continuous terrain vs D5');obj=np.load(z);v=obj['v'];self.assertEqual(stamp(src),str(obj['source']));self.assertEqual(stamp(f),str(obj['faces']));self.assertEqual(v.dtype,np.dtype('float32'));self.assertEqual(v.shape,src.shape);self.assertTrue(np.isfinite(v).all());self.assertTrue(np.array_equal(v[f[guard|water]],src[f[guard|water]]),'existing supports or water moved');self.assertTrue((v!=src).any(),'shader only');self.assertTrue(np.any(v[:,2]!=src[:,2]),'no height interpolation');d0=signed(src,f);d=signed(v,f);self.assertTrue((d[d0>0]>0).all(),'fold');self.assertTrue(np.all(d[d0==0]==0),'broken step');self.assertLessEqual(np.max(abs(v[:,2]-src[:,2])),.10001);self.assertLessEqual(np.max(np.linalg.norm(v[:,:2]-src[:,:2],axis=1)),.2001)
    self.assertTrue((R/'motion'/s/'field.png').stat().st_size>0)
    self.assertTrue(np.array_equal(obj['moved'],np.any((v!=src)[f],axis=(1,2))))
    print(s,len(src),int(obj['moved'].sum()),int(guard.sum()),int(water.sum()))
if __name__=='__main__':unittest.main()