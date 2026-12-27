import bpy, runpy
from pathlib import Path
D=Path(__file__).resolve().parent
a=runpy.run_path(str(D/'apply.py'))
s=bpy.context.scene
obj=next(o for o in s.objects if o.get('kind')=='building' and o.get('source_role')==0)
assert a['facet_sha'](obj.data)==obj.data['face_labels_sha256']
changed=obj.data.attributes['region_id'].data[0];changed.value+=1
try:a['apply'](s['site'])
except ValueError as ex:
    assert 'label drift' in str(ex),ex
else:raise AssertionError('silently accepted changed source region IDs')
assert not any(o.name.startswith('R3_')for o in s.objects)
print('LABEL_DRIFT_REJECTED_BEFORE_WRITES')
