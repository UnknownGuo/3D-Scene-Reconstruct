"""Independent non-destructive edit probe, intended for the isolated Blender runner.

Use -- /model.blend /out [part_id_or_name]. The source must already have
passed the scene audit. The probe is a transfer/selection check, not a change
to a delivered object; all writes except probe.json go to a temporary folder.
"""
from pathlib import Path
import hashlib, json, sys, tempfile
import bpy
import numpy as np


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def load(p):
    bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=True,use_scripts=False)
    bpy.context.view_layer.update()
    return bpy.context.scene


def inventory(scene):
    return {o.name:(o.type,str(o.get('part_id','')),str(o.get('source','')),np.array(o.matrix_world))
            for o in scene.objects}


def check_snapshot(scene,before,name,expected):
    now=inventory(scene)
    require(before.keys()==now.keys(),'Object identities changed')
    maximum=0.
    for key,entry in before.items():
        require(entry[:3]==now[key][:3],f'Provenance changed on {key}')
        matrix=expected if key==name else entry[3]
        delta=float(np.max(np.abs(matrix-now[key][3])))
        require(np.isfinite(delta) and delta<=2.e-5,f'Unexpected transform on {key}: {delta} m')
        if key!=name: maximum=max(delta,maximum)
    return maximum


def probe(model,folder,wanted,report):
    checksum=digest(model)
    scene=load(model)
    before=inventory(scene)
    report.update(sha256=checksum,object_count=len(before))
    candidates=[]
    for ob in scene.objects:
        if ob.type not in ('MESH','CURVE','SURFACE','FONT') or ob.get('role') in ('reference','replacement'):
            continue
        if ob.children or ob.library or ob.hide_select or not ob.visible_get() or all(ob.lock_location):
            continue
        if ob.get('source') not in ('inferred','observed') or ob.name=='ReferenceBody':
            continue
        if wanted and wanted not in (ob.name,str(ob.get('part_id',''))):continue
        candidates.append(ob)
    require(candidates,'No independently selectable, visible and unlocked leaf detail to test')
    require(not wanted or len(candidates)==1,'Ambiguous object id, use a unique part_id')
    # Reproducible, neutral selection without scene-specific names.
    ob=min(candidates,key=lambda o:o.name)
    name=ob.name
    report.update(name=name,part_id=ob.get('part_id',name),candidate_count=len(candidates))
    for other in bpy.context.selected_objects:other.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active=ob
    require(ob.select_get() and bpy.context.active_object==ob,'Selection failed')
    axis=next(i for i,v in enumerate(ob.lock_location) if not v)
    ob.location[axis]+=.03125
    bpy.context.view_layer.update()
    expected=np.array(ob.matrix_world)
    delta=expected[:3,3]-before[name][3][:3,3]
    require(np.linalg.norm(delta)>.0001,'Edit produced no measurable displacement')
    report['displacement_m']=delta.tolist()
    check_snapshot(scene,before,name,expected)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        trial=Path(temp)/'probe.blend'
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(trial),check_existing=False,relative_remap=False,compress=True)
        report['max_unrelated_transform_delta']=check_snapshot(load(trial),before,name,expected)
        report['reopened_copy']=True
        check_snapshot(load(model),before,name,before[name][3])
    require(digest(model)==checksum,'Source digest changed')
    report.update(original_unchanged=True,restored=True,ok=True)


def run(args):
    model=Path(args[0])
    out=Path(args[1])
    out.mkdir(exist_ok=True,parents=True)
    r=dict(ok=False,errors=[],limitations='One detail transform only. Tests save/reopen and restoration from source. Does not test interactive Undo.')
    try:probe(model,out,args[2] if len(args)>2 else None,r)
    except Exception as exc:r['errors'].append(type(exc).__name__+': '+str(exc))
    (out/'probe.json').write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2))
    print(json.dumps(r,ensure_ascii=False))


if __name__=='__main__':
    run(sys.argv[sys.argv.index('--')+1:])
