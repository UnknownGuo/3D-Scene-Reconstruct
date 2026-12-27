"""First visible D5 surface at the center of each registered modeling crop."""
import bpy, json, numpy as np, hashlib
from pathlib import Path
from mathutils import Vector
D=Path(__file__).resolve().parent

def trace(s):
    hints=json.loads((D/'hints.json').read_text()).get(s['site'],{})
    results={}
    assert bpy.context.view_layer==s.view_layers[0]
    for q in json.loads(Path('arch/pi_review.json').read_text()):
        if q['site']!=s['site'] or q['id'] not in hints:continue
        results[q['id']]=rows=[]
        for v in q['views']:
            if v['role']!='modeling' or hashlib.sha256(Path(v['crop']).read_bytes()).hexdigest()!=v['crop_sha256']:raise ValueError('crop hash or role')
            xy=(np.array(v['crop_box'][:2])+v['crop_box'][2:])*.5
            mat=np.array(v['R']).T@np.linalg.inv(v['K']);org=Vector(v['C'])
            direction=Vector(mat@np.r_[xy,1])
            ok,p,n,i,o,m=s.ray_cast(bpy.context.evaluated_depsgraph_get(),org,direction)
            row=dict(seq=v['camera_seq'],camera=v['camera'],crop_sha=v['crop_sha256'],uv=xy.tolist(),id=None)
            if ok:
                row.update(id=o.get('stable_id',o.name),face=i,point=list(p),z=float(np.dot(np.array(p)-org,v['R'][2])))
                if o.get('kind')=='building':row.update(group=o.data.attributes['region_id'].data[i].value,role=o.data.attributes['surface_role'].data[i].value)
            rows.append(row)
    if set(results)!=set(hints):raise ValueError('hints/crops mismatch')
    return results
