from pathlib import Path
import sys,json,numpy as np
G=Path(__file__).resolve().parent;R=G.parents[1]/'round2';sys.path[:0]=[str(R/'src')]
from contact import Terrain
rt=R/'assembled_d5/plymouth/rt';t=Terrain(rt,json.loads((rt/'manifest.json').read_text())['terrain']);p=G/'retry_surface.json';tag='surface' if p.exists() else 'monotone'
r=json.loads((G/('retry_'+tag+'.json')).read_text())[0]
assert r['reason']=='eligible_display_candidate' and r['max_gap']<.005
for part in ['display','rt']:
 a=np.load(G/(tag+'_candidate_'+part+'.npz'));actual=t.local(a['v'][a['f']]);print(part,'minimum triangle gap',actual);assert 0.<=actual<.005,(part,'crossing not detected by toe vertices',actual)
print('PASS footprint test')
