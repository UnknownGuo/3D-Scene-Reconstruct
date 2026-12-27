"""Keep all seven original scene layers and add only locally supported alternatives."""
from pathlib import Path
import bpy,os,json,numpy as np
writer=Path(os.environ['CORE'])/'pack.py'
code=writer.read_text()
original='g = collection(name, d["layers"])'
assert code.count(original)==1
# Frozen exporter normally groups by role/source. Different exclusion masks must
# reside in separate collections for the optional layer to work in mixed scenes.
code=code.replace(original,'g = collection(name + (" · "+"-".join(map(str,d["layers"])) if len(p["layers"])>7 else ""), d["layers"])')
exec(compile(code,str(writer),'exec'),dict(__name__='__main__'))
p=json.loads(Path('plan.json').read_text());batch=p['refinement'];s=bpy.context.scene
s.name='建筑试验 · '+p['title'][:16];s['independent_acceptance']=False
s['ledger']='join.json';s['scope']='development; no independent acceptance, no promotion'
for mat in bpy.data.materials:
    color=tuple(mat.diffuse_color);mat.use_nodes=True
    for node in mat.node_tree.nodes:
        if node.type=='BSDF_PRINCIPLED':
            node.inputs['Base Color'].default_value=color;node.inputs['Roughness'].default_value=.80
targets=batch['modified']+batch['added']
for u in targets:
    o=bpy.data.objects[u];m=o.data
    m.polygons.foreach_set('use_smooth',np.zeros(len(m.polygons),dtype=bool));m.update()
    if o['role']!='roof':continue
    tags=np.empty(len(m.polygons),'i');m.attributes['auto_segment'].data.foreach_get('value',tags)
    f=np.empty(len(m.loops),'i');m.loops.foreach_get('vertex_index',f);f=f.reshape(-1,3)
    for t in np.unique(tags):
        interior=np.setdiff1d(np.unique(f[tags==t]),np.unique(f[tags!=t]))
        if len(interior):
            name='采光带与凸起' if 100<=t<500 else ('边缘' if t>=900 else '屋段')
            group=o.vertex_groups.new(name=name+'_%03d'%t)
            group.add(interior.tolist(),1.,'REPLACE')
    o['evidence_path']='objects/'+o['parent_id']+'/review.json'
for screen in bpy.data.screens:
    for ar in screen.areas:
        if ar.type=='VIEW_3D':
            shading=ar.spaces.active.shading;shading.show_object_outline=False;shading.show_cavity=True;shading.cavity_type='BOTH'
txt=bpy.data.texts.new('01 建筑复核说明')
txt.write('米制场景 · 内部开发复核。本轮没有启封备用照或封存照。\\n01 保留未通过回装检查的原模型。02 为电磁包实际几何。07 保留原疑似对象。\\n'.replace('\\n','\n'))
txt.write('01 层更新的建筑　'+('、'.join(batch['refit'])or '无')+'\n')
if batch['options']:
    txt.write('08 不重叠地显示候选和其余场景。09 仅看候选。橙色屋盖及其配套墙体均为推断，已从 01、02 层排除。\n')
    txt.write('候选建筑　'+'、'.join(batch['options'])+'\n')
txt.write('新建面标为 inferred，缺测部分请查看 join.json 和分栋记录。编辑屋盖可用顶点组，auto_segment 为面分区。\n')
bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=str(Path('model.blend').resolve()),check_existing=False,compress=True,relative_remap=False)
print('SAVED',p['site'],'altered or added',len(targets))
