"""Verify the two geometry members independently. This is not a complete glTF package."""
from pathlib import Path
import json,sys
G=Path(__file__).resolve().parent;sys.path.insert(0,str(G.parents[1]/'assets'))
import polyhaven_cache as ph
k='pine_sapling_small';d=G/'geometry_only';info=ph.query('/info/'+k);files=ph.query('/files/'+k)['gltf']['1k']['gltf'];entry='pine_sapling_small_1k.gltf'
rec=dict(provider='Poly Haven',id=k,page='https://polyhaven.com/a/'+k,license=ph.LICENSE,license_url=ph.LICENSE_URL,terms_url=ph.TERMS_URL,authors=info['authors'],files={},entry=entry,scope='geometry only; no textures; independent provider member verification')
for name,row in ph.files(files):
 if name not in (entry,k+'.bin'):continue
 assert row['url'].startswith('https://dl.polyhaven.org/');rec['files'][name]=dict(size=row['size'],md5=row['md5'],url=row['url'],sha256=ph.verify_bytes(d/ph.safe_path(name),row))
assert len(rec['files'])==2
(d/'asset-lock.json').write_text(json.dumps(rec,indent=1));print(ph.load_cache(d))
