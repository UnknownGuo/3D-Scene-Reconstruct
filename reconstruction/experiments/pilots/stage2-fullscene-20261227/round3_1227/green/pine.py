"""Build the fifth CC0 canopy. No trunk or scene transform is imported from the asset."""
import sys, json, shutil
from pathlib import Path
import numpy as np
G=Path(__file__).resolve().parent;R=G.parents[1]/'round2'
sys.path[:0]=[str(R.parent/'assets'),str(R/'src')]
from source import acquire
from crown_proxy import build
from curate import curate
from core import sha
import polyhaven_cache as ph
key='pine_sapling_small';rec=ph.load_cache(G/'geometry_only');p=G/'geometry_only'/rec['entry'];assert rec['id']==key and rec['license']=='CC0-1.0'
src=json.loads(p.read_text());binname=src['buffers'][0]['uri'];assert binname in rec['files']
binpath=p.parent/binname; m=next(x for x in src['meshes'] if x['name']==key+'_c'); t=next(x for x in m['primitives'] if src['materials'][x['material']]['name']==key+'_twig')
# The supplier's twig mesh carries the needle silhouette. Decode its raw glTF buffers in local metres.
def read(i,dtype,n,code):
 a=src['accessors'][i];b=src['bufferViews'][a['bufferView']];assert b['buffer']==0 and 'byteStride' not in b and a['componentType']==code and b['byteLength']==a['count']*n*4
 return np.fromfile(binpath,dtype=dtype,count=a['count']*n,offset=b['byteOffset']+a.get('byteOffset',0))
v=read(t['attributes']['POSITION'],'<f4',3,5126).reshape(-1,3)[:,[0,2,1]];v[:,1]*=-1;f=read(t['indices'],'<u4',1,5125).reshape(-1,3)
assert f.max()<len(v) and np.isfinite(v).all();raw=G/'pine.raw.npz'
np.savez_compressed(raw,vertices=v,triangles=f,material=np.zeros(len(f),'i4'),materials=['foliage proxy: '+key+'_twig'])
ready=G/'ready';ready.mkdir(exist_ok=True)
for x in (R/'trees/ready').glob('*.crown.*'):
 shutil.copyfile(x,ready/x.name);assert sha(x)==sha(ready/x.name)
path=G/(key+'.crown.npz');build(raw,p.parent/'asset-lock.json',path,.027)
with np.load(path) as z:a=dict(z)
meta=json.loads(str(a['meta']));meta.update(source_binary_sha256=sha(binpath),source_lock_sha256=sha(p.parent/'asset-lock.json'),source_component=m['name'],source_material=key+'_twig',preprocessing='volumetric envelope of needle-bearing twig mesh; local Y-up to Z-up',geometry='natural conifer canopy proxy; not a species, age or scale observation');a['meta']=json.dumps(meta);np.savez_compressed(path,**a)
curate(path,ready)
