"""Compare regenerated physical bundles and decoded Blender scene semantics, not container timestamps."""
from core import *
import sys
def compare(a,b):
    def listing(base):
        return {x.relative_to(base).as_posix():sha(x)for x in sorted(base.rglob('*')) if x.is_file() and '__pycache__'not in x.parts}
    x=listing(a/'rt');y=listing(b/'rt')
    req(x==y,('different exports',a,sorted(k for k in x.keys()|y.keys() if x.get(k)!=y.get(k))[:8]))
    req(sha(a/'load_options.json')==sha(b/'load_options.json'),'solver settings')
    aa,bb=[load(q/'blend_check.json')for q in (a,b)]
    left,right=aa.pop('model_sha256'),bb.pop('model_sha256')
    req(left==sha(a/'model.blend')and right==sha(b/'model.blend')and aa==bb and aa['status']=='pass','Blender contents')
    ra,rb=[load(q/'rt_check.json')for q in (a,b)]
    for k in ('status','mesh_id_count','faces','solids','vertices','properties','file_sha256','all_positions_bitwise','all_indices_bitwise'):req(ra[k]==rb[k],k)
    return dict(rt_files=len(x),rt_bundle_bytes_equal=True,blender_semantic_check=True,manifest_sha=x['manifest.json'],blender_source=left,blender_repeat=right,ids=aa['full'])
if __name__=='__main__':
    one,two=map(Path,sys.argv[1:3]);d={}
    for stage in ('stage1','stage2'):
        for s in sites:
            d[stage+'/'+s]=compare(one/stage/s,two/stage/s)
            print('equivalent',stage,s,d[stage+'/'+s]['rt_files'],flush=True)
    save(two/'qa/replication.json',d)
