"""One public outdoor task from arbitrary original photographs; reuse only identically signed stage receipts."""
from coreio import *
from lock_scene import mutable,verify
import argparse
def dependency():
    parts=[X/n for n in ('runtime.sh','coreio.py','ingest.py','sfm.py','semantic.py','dense.py','cameragroups.py','preflight.py','observation.py','votes.py','builders.py','frame_scene.py','export_scene.py','check_scene.py','view.py','zbuffer.c','architect.py','vision_session.py','vision_worker.py','roof_tools.py','wall_tools.py','panels.py','bake.py','evidence_tools.py','export_detail.py','detail_view.py','workflow.py','detail.sh','export.sh','display_detail.sh','start.sh','reconstruct.sh')]
    parts+=sorted(p for k in ['v5','v5p','rc5'] for p in (P/'src'/k).glob('*.py'))
    parts+=[P/'src/dji_meta.py',P/'src/t07_semantics.py',P/'configs/scene_vocab_macro7.json',P/'assets/vehicles/library.json',P/'releases/v5-01/viewport.blend']
    return {str(f.relative_to(P)):sha(f) for f in parts}

def stage_outputs(root, name, targets):
    if name == 'edit' and load(root / 'agent/result.json')['status'] != 'abstain':
        return [*targets, 'agent/Building.blend', 'agent/decision.json', 'agent/asset-check.json']
    return targets


def pipeline(root,key,batch,images,goal,subject):
    if (root/'freeze.json').exists():
        verify(root);source=load(root/'source.json')
        require(Path(source['root'])==images,'different frozen source')
        if goal=='audit':
            if not (root/'evaluation/result.json').exists():safe_run([V,'-u',X/'audit_photo.py',key,batch],root/'evaluation.log',env(),X)
            if not (root/'evaluation/overlays.json').exists():safe_run([V,'-u',X/'inspect_holdout.py',key,batch],root/'checks.log',env(),X)
        log('immutable release',root);return
    mutable(root)
    job=root/'workflow.json'
    spec=dict(key=key,batch=batch,folder=str(images),inputs=dependency())
    if job.exists():
        require(load(job)['spec']==spec,'code or input changed. Choose another --batch.')
    else:
        require(not (root/'source.json').exists(),'unmanaged working directory. Use a fresh --batch.')
        save(job,dict(spec=spec,started=stamp()))
    phases=['inspect','sparse','geometry','coarse','refined','audit']
    stages=[
        ('inspect','index',[V,X/'preflight.py',key,batch,images],['source.json']),
        ('sparse','intrinsics',[V,X/'preflight.py',key,batch,images,'--features'],['source.json']),
        ('sparse','sparse',[V,X/'sfm.py',key,batch,images],['features.json','matches.json','models.json']),
        ('geometry','dense',[V,X/'dense.py',key,batch],['alignment.json','dense_plan.json','depth.json','fusion.json','mvs/fused.ply']),
        ('coarse','semantics',[GP,X/'semantic.py',key,batch],['semantic.json','masks/binding.json']),
        ('coarse','grid',[V,X/'observation.py',key,batch],['geometry/extent.json','geometry/cloud.npz','geometry/survey.json']),
        ('coarse','vote',[V,X/'votes.py',key,batch],[
            'map/grid.npz', 'map/plane.npz', 'map/semantic_votes.npz', 'map/water.npz',
            'map/domain.json', 'map/water.json', 'map/evidence.json']),
        ('coarse','objects',[V,X/'builders.py',key,batch],['assembly/inventory.json','assembly/solids.npz','assembly/land.npz','assembly/coarse.json']),
        ('coarse','blender',['bash',X/'export.sh',key,batch],['assembly/Scene.blend','assembly/qa.json','assembly/Scene.ui.json','assembly/render.npz']),
        ('coarse','render',[V,X/'view.py',key,batch],['assembly/scene.png','assembly/overhead.png']),
        ('refined','edit',[V,X/'architect.py',key,batch]+([subject] if subject else []),['agent/result.json']),
        ('audit','freeze',[V,X/'lock_scene.py',key,batch],['freeze.json']),
        ('audit','localize',[V,X/'audit_photo.py',key,batch],['evaluation/result.json']),
        ('audit','verify',[V,X/'inspect_holdout.py',key,batch],['evaluation/overlays.json'])]
    receipts=root/'receipts';receipts.mkdir(exist_ok=True)
    prior=fingerprint(spec)
    for stage,name,cmd,targets in stages:
        if phases.index(stage)>phases.index(goal):break
        file=receipts/(name+'.json')
        inp=fingerprint(dict(upstream=prior,command=cmd))
        if file.exists():
            data=load(file)
            require(data['inputs'] == inp and
                    outputs_match(root, data.get('outputs'), stage_outputs(root, name, targets)),
                    'changed ' + name + ' results')
            if name=='index':
                from ingest import verified
                manifest,_=verified(root)
                require({f['rel_path'] for f in manifest['files']}=={str(p.relative_to(images)) for p in images.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg')},'folder contents changed')
            log('reused',name)
        else:
            execution=safe_run(cmd,receipts/(name+'.log'),env(),X)
            targets = stage_outputs(root, name, targets)
            data=dict(inputs=inp,outputs={f:sha(root/f) for f in targets},step=execution)
            save(file,data)
        prior=fingerprint(data)
    log('reached',goal,root)
def main():
    ap=argparse.ArgumentParser(description='Calibrated multi-view outdoor building agent. Linux local use.')
    ap.add_argument('--id',required=True,help='arbitrary new task key')
    ap.add_argument('--images',type=Path,required=True,help='original JPEG folder')
    ap.add_argument('--batch',default='exp01')
    ap.add_argument('--through',choices=['inspect','sparse','geometry','coarse','refined','audit'],default='refined')
    ap.add_argument('--building',help='optional inventory ID, otherwise automatic')
    a=ap.parse_args()
    root=path_for(a.id,a.batch)
    require(not a.building or re.fullmatch(r'[a-zA-Z0-9_-]{1,45}',a.building),'invalid building ID')
    with exclusive(root,'workflow'):pipeline(root,a.id,a.batch,a.images.resolve(),a.through,a.building)
if __name__=='__main__':main()
