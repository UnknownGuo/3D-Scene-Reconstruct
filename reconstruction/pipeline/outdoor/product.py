"""A single command for a new outdoor flight. Reuses pilot geometry, preserves baseline and new decisions."""
from coreio import *
from lock_scene import verify,mutable
from workflow import dependency
import argparse
def provenance():
    d=dependency()
    for f in ['context.sh','context_asset.py','product.py','survey.sh','continuity.py','water_guard.py','guarded.sh','diagnose.py','crop_objects.py','inspect_holdout.py','audit_photo.py','lock_scene.py']:
        d[str(Path('outdoor')/f)]=sha(X/f)
    return d
def step(root,tag,cmd,files):
    f=root/'timeline'/(tag+'.json');f.parent.mkdir(exist_ok=True)
    sig=fingerprint([str(x) for x in cmd])
    if f.exists():
        data=load(f)
        require(data['call']==sig and all(sha(root/n)==h for n,h in data['sha'].items()),'inconsistent stage '+tag)
        log('reuse',tag);return
    exe=safe_run(cmd,root/'timeline'/(tag+'.log'),env(),X)
    save(f,dict(execution=exe,call=sig,sha={v:sha(root/v) for v in files}))
def main():
    ap=argparse.ArgumentParser(description='Outdoor image-to-Blender with local building agent and read-only checks')
    ap.add_argument('--id',required=True,help='unique alphanumeric scene identifier, dashes or underscores')
    ap.add_argument('--images',type=Path,required=True,help='path to the original geotagged JPEGs')
    ap.add_argument('--batch',default='sample01')
    ap.add_argument('--through',default='refined',choices=['inspect','sparse','geometry','coarse','refined','audit'])
    ap.add_argument('--pilot-batch',help='reuse a managed baseline batch with identical source and code')
    ap.add_argument('--building',help='optional confirmed building ID from the generated inventory')
    a=ap.parse_args()
    root=path_for(a.id,a.batch);trial=a.pilot_batch or a.batch+'_pilot';pilot=path_for(a.id,trial)
    require(root!=pilot,'separate baseline batch required')
    if a.building:require(re.fullmatch(r'[0-9A-Za-z_-]{1,45}',a.building),'invalid building id')
    first=a.through if a.through in ['inspect','sparse','geometry'] else 'coarse'
    raw=a.images.resolve()
    require(raw.is_dir(),'input images do not exist')
    if first!='coarse':
        subprocess.run(['bash',X/'reconstruct.sh','--id',a.id,'--images',raw,'--batch',trial,'--through',first],env=env(),check=True)
        return
    with exclusive(root,'product'):
        file=root/'pipeline.json'
        spec=dict(key=a.id,batch=a.batch,folder=str(raw),parent=trial,code=provenance())
        if file.exists():
            require(load(file)['spec']==spec,'source or code changed. Select a fresh batch.')
        else:
            require(not (root/'source.json').exists(),'reserved namespace. Choose a new batch.')
            save(file,dict(spec=spec,time=stamp()))
        if not (root/'freeze.json').exists():
            mutable(root)
            safe_run(['bash',X/'reconstruct.sh','--id',a.id,'--images',raw,'--batch',trial,'--through','coarse'],root/'pilot.log',env(),X)
            step(root,'pilot_diagnostic',[V,X/'diagnose.py',a.id,trial],[])
            step(root,'outdoor',['bash',X/'guarded.sh',a.id,trial,a.batch],['variant.json','assembly/Scene.blend','assembly/Scene.ui.json','assembly/qa.json','assembly/land.npz','assembly/solids.npz','assembly/inventory.json','diagnostics/health.json'])
            if a.through=='coarse':log('ready',root/'assembly/Scene.blend');return
            argv=[V,'-u',X/'architect.py',a.id,a.batch]+([a.building] if a.building else [])
            step(root,'agent',argv,['agent/result.json'])
            result=load(root/'agent/result.json')
            if result['status']!='abstain':
                require(sha(root/'agent/Building.blend')==result['asset']['sha256'],'asset changed')
                log('ready',root/'agent/Building.blend')
                target=next(q for q in load(root/'assembly/inventory.json') if q['id']==result['id'])
                if result['status']=='accepted' and target['status']!='candidate':
                    step(root,'insert',['bash',X/'context.sh',root,root/'agent',root/'context'],['context/Context.blend','context/placement.json','context/Context.ui.json'])
                    log('placed',root/'context/Context.blend')
            else:log('abstained',result['reason'])
            if a.through=='refined':return
            step(root,'freeze',[V,X/'lock_scene.py',a.id,a.batch],['freeze.json'])
        else:
            verify(root);require(not a.building or a.building==load(root/'agent/result.json').get('id'),'cannot edit frozen target')
        if a.through=='audit':
            step(root,'query',[V,'-u',X/'audit_photo.py',a.id,a.batch],['evaluation/result.json'])
            step(root,'projection',[V,'-u',X/'inspect_holdout.py',a.id,a.batch],['evaluation/overlays.json'])
            verify(root)
        log('output',root)
if __name__=='__main__':main()
