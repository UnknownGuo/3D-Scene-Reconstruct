"""Production-shaped research entry: shared coarse pipeline, altitude check and bounded interactive single-building reviewer."""
from coreio import *
from product import provenance,step
from lock_scene import mutable,verify
import argparse
def revision():
    d=provenance()
    paths=[X/x for x in ['outdoor.sh','integrated.py','reference_audit.py','agent_loop.py','competition.py','fork_review.py','witness.py','AGENT_REVIEW.md','RETRY.md','QA_PROTOCOL.md','building_view.py','report/building.template','report/building.js']]
    paths.extend((P/'assets/vehicles').glob('*.npz'))
    paths.extend([P/'src/v5/display.sh',X/'models/Qwen3-VL-4B-Instruct/PINNED.json'])
    d.update({str(t.relative_to(P)):sha(t) for t in paths})
    return d
def parser(*, whole_scene=False):
    ap=argparse.ArgumentParser(description='Reconstruct a private outdoor JPEG survey with local assets. The subject, if specified, must exist in the inventory.')
    ap.add_argument('--id',required=True,help='isolated output directory key, independent of camera type')
    ap.add_argument('--images',required=True,type=Path,help='unmodified geotagged JPEG survey directory')
    ap.add_argument('--batch',default='outdoor01')
    ap.add_argument('--pilot-batch',help='reuse an identical, managed baseline computation')
    stages=['inspect','sparse','geometry','coarse','refined','audit']
    if whole_scene:
        stages.append('lod22')
        options=ap.add_argument_group('whole scene, --through lod22')
        options.add_argument('--lod22-work',type=Path,help='fresh private directory for exchange and review ledgers')
        options.add_argument('--dest',type=Path,help='delivery parent, separate from observations and ledgers')
        options.add_argument('--rt-python',help='Python executable with Sionna RT')
        options.add_argument('--title',help='display title in the delivered scene')
    ap.add_argument('--through',default='refined',choices=stages)
    ap.add_argument('--building',help='optional retained inventory ID. Omit for visual selection')
    return ap
def prepare(a):
    root=path_for(a.id,a.batch)
    trial=a.pilot_batch or a.batch+'_pilot'
    pilot=path_for(a.id,trial)
    raw=a.images.resolve()
    require(raw.is_dir() and pilot!=root,'need an image directory and separate pilot and output identifiers')
    require(not a.building or re.fullmatch(r'[A-Za-z0-9_-]{1,45}',a.building),'invalid building key')
    return root,trial,pilot,raw
def preflight(key,trial,pilot):
    from reference_audit import audit
    d=audit(key,trial)
    if d['warning']:log('CHECK HEIGHT REFERENCES. Flight offsets are inconsistent. Relative height can also reset with take-off. Independent control advised.',d['span'])
    return d
def finish(root, site, raw, pilot, building, stop, *, revision_fn=None, step_fn=None):
    """Use the caller's revision and stage execution policy without cloning module globals."""
    if revision_fn is None:
        revision_fn = revision
    if step_fn is None:
        step_fn = step
    info=root/'review_version.json'
    now=dict(code=revision_fn(),source=sha(root/'source.json'),coarse=sha(root/'assembly/Scene.blend'),images=str(raw),trial=pilot.name)
    if info.is_file():require(load(info)==now,'flight, revision, or scene changed. Choose a fresh batch.')
    else:
        mutable(root);require(not (root/'agent').exists(),'retain prior agent output in a separate batch')
        save(info,now)
    target=load(root/'source.json')
    require(Path(target['root'])==raw and target['key']==site and target==load(pilot/'source.json'),'input mismatch')
    if (root/'freeze.json').is_file():
        verify(root)
        require(not building or load(root/'agent/result.json').get('id')==building,'frozen building cannot be replaced')
    else:
        mutable(root)
        args=[V,'-u',X/'agent_loop.py',site,root.name]+([building] if building else [])
        step_fn(root,'building_review',args,['agent/result.json','review.json'])
        result=load(root/'agent/result.json');log('building result',result['status'],result.get('id'),result.get('model'))
        if result['status']!='abstain':
            agent=root/'agent'
            require(sha(agent/'Building.blend')==result['asset']['sha256'] and sha(agent/'decision.json')==result['decision_sha'],'changed asset')
            require(load(agent/'decision.json')['coarse_sha']==now['coarse'],'wrong coarse asset')
            if result['status']=='accepted':
                item=next(x for x in load(root/'assembly/inventory.json') if x['id']==result['id'])
                require(item['status']!='candidate' and item['cls']=='building','unverified building')
                step_fn(root,'place',['bash',X/'context.sh',root,agent,root/'context'],['context/Context.blend','context/placement.json','context/Context.ui.json'])
                log('in scene',root/'context/Context.blend')
            step_fn(root,'viewer',[V,X/'building_view.py','--local',site,root.name],['agent/Inspect.html'])
            log('building',agent/'Building.blend','open viewer',agent/'Inspect.html')
        else:log('no supported subject',result['reason'])
        from witness import check_agent
        q=check_agent(root,{r['name']:r for r in target['files'] if r['role']=='model'},set(load(root/'undistorted.json')['images']))
        save(root/'diagnostics/decisions.json',q)
        if stop=='refined':return
        step_fn(root,'freeze',[V,X/'lock_scene.py',site,root.name],['freeze.json'])
    if stop=='audit':
        step_fn(root,'query',[V,'-u',X/'audit_photo.py',site,root.name],['evaluation/result.json'])
        step_fn(root,'projection',[V,'-u',X/'inspect_holdout.py',site,root.name],['evaluation/overlays.json'])
        verify(root)
        log('verified',root/'evaluation/result.json')
def main():
    a=parser().parse_args()
    root,trial,pilot,raw=prepare(a)
    stage=a.through if a.through in ['inspect','sparse','geometry'] else 'coarse'
    call=['bash',X/'survey.sh','--id',a.id,'--images',raw,'--batch',a.batch,'--pilot-batch',trial]
    with exclusive(root,'integrated'):
        if (root/'freeze.json').exists():
            require((root/'review_version.json').exists(),'frozen by a different procedure')
            finish(root,a.id,raw,pilot,a.building,a.through);return
        mutable(root)
        if not (pilot/'source.json').exists() and stage!='inspect':
            subprocess.run([*call,'--through','inspect'],env=env(),check=True)
            preflight(a.id,trial,pilot)
        subprocess.run([*call,'--through',stage],env=env(),check=True)
        if not (pilot/'freeze.json').exists():preflight(a.id,trial,pilot)
        if a.through in ['inspect','sparse','geometry','coarse']:return
        finish(root,a.id,raw,pilot,a.building,a.through)
if __name__=='__main__':main()
