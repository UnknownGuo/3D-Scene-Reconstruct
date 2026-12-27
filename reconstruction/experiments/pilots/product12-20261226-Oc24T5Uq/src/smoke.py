"""Run with python -I in a freshly extracted stage directory."""
from pathlib import Path
import sys,json,math
root=Path.cwd().resolve()
sys.path.insert(0,str(root))
from rt import scene_tools as api
from rt.geo import to_local,from_local,to_enu,enu_to_local
import numpy as np
def check(a,reason):
    if not a:raise ValueError(reason)
check(api.HERE==(root/'rt').resolve(),'unexpected source path')
m=api.info()
scene=api.load(frequency_hz=3.5e9)
names={row['id'] for row in m['objects']}
check(set(scene.objects)==names and m['mode']=='welded' and not api.solver_options()['edge_diffraction'],'filter or material-split')
point=np.array([4.511,-2.43,1.953])
x=to_local(*from_local(*point))
y=enu_to_local(*to_enu(*point))
err=max(float(np.linalg.norm(x-point)),float(np.linalg.norm(y-point)))
check(err<.001,'coordinates')
groups=[m['objects'][0],m['objects'][-1]]
for r in groups:check(len(api.groups(r['id']))==r['faces'],'attribute offsets')
records={i:q['kind'] for i,q in m['entities'].items() if not q['meta'].get('parent')}
pick=[next((i for i,v in records.items()if v==k),None)for k in ('vehicle','bridge')]
pick=[i for i in pick if i]
warnings=[]
if not pick:pick=[next(i for i,v in records.items()if v=='canopy')]
family=set()
for ident in pick:
    kin=set(api.assembly(ident));check(set(api.components(ident))<=kin,'partial family')
    if records[ident]=='bridge':check(len(kin)>=3,'bridge parts')
    if records[ident]=='vehicle':check(len(kin)>=3,'vehicle parts')
    family.update(kin)
del scene
changed=api.load(frequency_hz=4.9e9,exclude=pick)
check(set(changed.objects)==names-family and abs(float(np.asarray(changed.frequency).flat[0])-4.9e9)<1024,'ablation or frequency')
record=dict(site=m['site'],stage=m['stage'],objects=len(names),removed=sorted(family),originals=pick,remaining=len(changed.objects),roundtrip_m=err,welded=True,passed=True)
Path(sys.argv[1]).write_text(json.dumps(record,indent=1)+'\n')
print(record)
