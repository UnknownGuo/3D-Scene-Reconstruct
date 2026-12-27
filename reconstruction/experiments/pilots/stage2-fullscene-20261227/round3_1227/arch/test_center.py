import bpy, json, runpy
from pathlib import Path
D=Path(__file__).resolve().parent
s=bpy.context.scene
if (D/'center.py').exists():
    result=runpy.run_path(str(D/'center.py'))['trace'](s)
else:result={}
if s['site']=='b_block':
    rows=result.get('B014',[])
    assert len(rows)==3 and all(v['id']=='B014' and v['group']==2 and v['face']==677 for v in rows),rows
if s['site']=='industrial':
    rows=result.get('B046',[])
    assert len(rows)==2 and all(v['id']=='B048' and v['face']==110 for v in rows),rows
    assert all(v['id']=='B045' for v in result['B045'])
print('CENTER',s['site'],result,flush=True)
(D/('center_'+s['site']+'.json')).write_text(json.dumps(result,indent=1))
