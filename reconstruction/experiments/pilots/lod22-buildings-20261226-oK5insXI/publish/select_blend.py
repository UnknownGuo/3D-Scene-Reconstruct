"""Create a viewing copy containing an extra switch. The exported reference file stays immutable."""
from pathlib import Path
import bpy,runpy,os,json
runpy.run_path(str(Path(os.environ['X'])/'src'/'batch_blend.py'),run_name="__main__")
data=json.loads(Path('switch.json').read_text())
scene=bpy.context.scene
assert len(scene.view_layers)==10 and bpy.context.view_layer.name.startswith('01')
scene['review_variant']='additional viewing layer 10; selection on development data only'
scene['review_evidence']='review_view.json'
note=bpy.data.texts['01 建筑复核说明']
note.write('本文件为独立查验副本 review.blend。01 至 09 与 model.blend 相同，02 对应原电磁包。\n')
note.write('10 仅切换部分候选。在建模与复核机位中分别汇总，30、50、80 厘米三个阈值均不低于冻结版与 01，另检查组合接触。\n')
note.write('10 中未启用的候选仍可在 08、09 查阅。此选择使用了开发数据，不能当作独立精度验证。\n')
note.write('10 中开启的候选　'+('、'.join(data['selected'])or'无')+'\n')
note.write('10 中未开启的候选　'+('、'.join(data['withheld'])or'无')+'\n')
for o in scene.objects:
    if o.type=='MESH' and o['variant']=='candidate' and o['cls']=='building':
        o['review_view_10']=o['parent_id']in data['selected']
        assert bool(o['review_view_10'])==(o.name in scene.view_layers[9].objects)
for layer in scene.view_layers:layer.use=layer.name.startswith('01')
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=str(Path('model.blend').resolve()),check_existing=False,compress=True,relative_remap=False)
print('VIEWING_COPY',data['site'],len(data['selected']))
