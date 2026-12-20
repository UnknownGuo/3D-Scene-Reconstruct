"""Review only. Ray-depth residuals for the fixed set of development hits."""
import bpy, json, csv
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

a=json.loads(Path('/in/asset.json').read_text())
bpy.ops.wm.open_mainfile(filepath='/model.blend',load_ui=False,use_scripts=False)
deps=bpy.context.evaluated_depsgraph_get()
verts=[];triangles=[];sources={};materials=set();objects=[]
ref=bpy.data.objects['ReferenceBody']
for ob in bpy.context.scene.objects:
    if not ob.visible_get() or ob.hide_render or ob.type in ('EMPTY','LIGHT','CAMERA'):continue
    e=ob.evaluated_get(deps);mesh=e.to_mesh()
    try:
        mesh.calc_loop_triangles()
        start=len(verts)
        verts.extend(e.matrix_world @ v.co for v in mesh.vertices)
        triangles.extend([start+i for i in t.vertices] for t in mesh.loop_triangles)
        src=ob.get('source','unknown')
        sources[src]=sources.get(src,0)+1
        objects.append(dict(name=ob.name,source=src,parts=len(mesh.loop_triangles),evidence=str(ob.get('evidence',''))[:180]))
        materials.update(m.name for m in mesh.materials if m)
    finally:e.to_mesh_clear()
base=BVHTree.FromPolygons(a['vertices'],a['faces'])
new=BVHTree.FromPolygons(verts,triangles,all_triangles=True)
views={v['name']:(Vector(v['center']),Vector(v['R'][2])) for v in a['views']}
res=[]
for pt in csv.DictReader(open('/in/samples.csv')):
    cam,z=views[pt['frame']]
    p=Vector(tuple(float(pt[k]) for k in 'xyz'))
    direction=(p-cam).normalized()
    row=[]
    for tree in (base,new):
        hit=tree.ray_cast(cam,direction)[0]
        row.append(abs((hit-p).dot(z)) if hit is not None else np.inf)
    res.append(row)
t=np.asarray(res)
both=np.isfinite(t).all(axis=1)
out={'ok':True,'target':a['target'],'count':len(res),'paired':int(both.sum()),
     'part_sources':sources,'materials':sorted(materials),'triangles':len(triangles),'objects':objects,
     'note':'Development evidence only. Each missed ray is a failure for the fixed-denominator inlier ratio. Depth errors on paired returns only.'}
for i,name in enumerate(('base','candidate')):
    p=t[both,i]
    out[name]=dict(median=float(np.median(p)) if len(p) else None,
        p90=float(np.quantile(p,.90)) if len(p) else None,
        miss=int(np.isinf(t[:,i]).sum()),within=int((t[:,i]<=.8).sum()))
Path('/out/probe.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
# Temporarily switch off collections in this disposable, read-only process only.
groups=[g for g in bpy.data.collections if 'inferred' in g.name.lower() or '推断' in g.name]
visible=lambda:{ob.name for ob in bpy.context.scene.objects if ob.visible_get() and not ob.hide_render}
all_visible=visible()
predicted={ob.name for ob in bpy.context.scene.objects if ob.get('source')=='inferred'} & all_visible
observed={ob.name for ob in bpy.context.scene.objects if ob.get('source')=='observed'} & all_visible
old=[(g,g.hide_viewport,g.hide_render) for g in groups]
for g,_,_ in old:g.hide_viewport=g.hide_render=True
bpy.context.view_layer.update()
hidden=all_visible-visible()
for g,v,r in old:g.hide_viewport=v;g.hide_render=r
bpy.context.view_layer.update()
out['layers']=dict(count=len(groups),visible_inferred=len(predicted),removed=len(predicted&hidden),
                    collateral_observed=len(observed&hidden),restored=visible()==all_visible,
                    missing_inferred=sorted(predicted-hidden)[:10])
Path('/out/probe.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
