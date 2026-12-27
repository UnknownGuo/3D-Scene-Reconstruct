"""Compare center rays in the D5 full layer and R3; no synthetic cameras."""
import bpy,runpy,json,os,numpy as np,hashlib
from pathlib import Path
from mathutils import Vector
D=Path(__file__).resolve().parent;s=bpy.context.scene;site=s['site']
assert bpy.context.view_layer==s.view_layers[0]
plan=json.loads((D/'approved'/(site+'.json')).read_text());cams=json.loads(Path('arch/out',site,'modeling_cameras.json').read_text())
result=[]
for after in [False,True]:
    if after and not os.getenv('R3_BEFORE'):
        runpy.run_path(str(D/'apply.py'))['apply'](site)
    deps=bpy.context.evaluated_depsgraph_get()
    for x in plan['extras']:
        v=np.array(x['v']);ev=x['evidence'];centre=v[4:].mean(0) if after else v[:4].mean(0)
        for a in ev['views']:
            c=cams[str(a['seq'])];o=Vector(c['C']);dirn=Vector(centre)-o
            assert c['camera']==a['camera'] and c['role']=='modeling'
            ok,pt,n,i,ob,mat=s.ray_cast(deps,o,dirn)
            assert ok and ob.name==(x['id'] if after else x['parent']),(x['id'],a['camera'],ob.name if ok else None)
            if not after:assert ob.data.attributes['region_id'].data[i].value==ev['group']
            delta=float(np.linalg.norm(np.array(pt)-centre));assert delta<.001
            result.append(dict(id=x['id'],stage='R3'if after else'D5',first_hit=ob.name,face=i,delta_m=delta,camera=a['camera']))
print('FIRST_HITS',site,len(result)//2,'pairs',max((x['delta_m']for x in result),default=0))
(D/('approved_rays_'+site+'.json')).write_text(json.dumps(result,sort_keys=True))