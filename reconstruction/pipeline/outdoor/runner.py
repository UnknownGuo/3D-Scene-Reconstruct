"""Main survey entry. Keep component versions immutable. Retain the original, terrain and structure stages."""
from coreio import *
from builders import clone
from lock_scene import mutable,verify
import integrated,product

STRUCTURE_OUTPUTS = (
    'structure.json', 'source.json', 'assembly/Scene.blend', 'assembly/Scene.ui.json',
    'assembly/qa.json', 'assembly/land.npz', 'assembly/render.npz', 'assembly/solids.npz',
    'assembly/inventory.json', 'diagnostics/health.json',
)


def revision():
    code=integrated.revision()
    names=['run_outdoor.sh','runner.py','plateaus.py','spans.py','structure_pass.py','structure.sh','BROAD.md','TILED.md','tile_views.py','adaptive.py','tiled.py','scene_view.py','report/scene.js','report/scene.template']
    code.update({str((X/f).relative_to(P)):sha(X/f)for f in names})
    return code
def setup(a):
    root,trial,pilot,raw=integrated.prepare(a)
    grade=path_for(a.id,a.batch+'_floor')
    require(len({pilot,root,grade})==3,'three distinct stage identifiers required')
    require(not any(raw.is_relative_to(f)or f.is_relative_to(raw)for f in [root,pilot,grade]),'input inside output')
    return root,trial,pilot,raw,grade
def runstep(root,tag,cmd,files):
    if tag=='building_review':
        ix=cmd.index(X/'agent_loop.py')
        cmd=[*cmd[:ix],X/'tiled.py',*cmd[ix+1:]]
        files=['agent/result.json','tile-revision.json','agent/input.json','agent/trace.json']
    if tag=='freeze':
        result=load(root/'agent/result.json')
        if result['status']!='abstain':
            require(load(root/'agent/boundary.json')['passed'],'failed building guard')
        verify_round(root)
    return product.step(root,tag,cmd,files)
def verify_round(root):
    m=load(root/'instance.json')
    require(m['revision']==revision(),'new source revision, start a separate batch')
    receipt=load(root/'timeline/structure.json')
    require(outputs_match(root, receipt.get('sha'), STRUCTURE_OUTPUTS),'scene changed')
    run=load(root/'structure.json')
    src=load(root/'source.json')
    require(src['key']==m['site'] and src['root']==m['images'] and fingerprint(src['files'])==src['digest']==run['source'],'image mismatch')
    expected=path_for(m['site'],m['pilot'])
    grade=path_for(m['site'],m['floor'])
    require(load(expected/'source.json')==src==load(grade/'source.json'),'upstream flight changed')
    require(run['parent']==grade.name and sha(grade/'assembly/Scene.blend')==run['old_scene'],'upstream scene changed')
    if run['applied']:
        for n,f in [('inventory.json','output_inventory'),('land.npz','ground'),('section_evidence.npz','demotion_map')]:
            require(sha(root/'assembly'/n)==run[f],'invalid structure '+f)
    else:require((root/'assembly').resolve()==(grade/'assembly').resolve(),'incorrect no-edit handover')
    raw=Path(src['root'])
    names={t['rel_path']:t['sha256'] for t in src['files']}
    paths=[f for f in raw.rglob('*')if f.suffix.lower()in ('.jpeg','.jpg')and f.is_file()]
    require(set(str(f.relative_to(raw))for f in paths)==set(names),'photo list changed')
    for f in paths:require(f==f.resolve() and sha(f)==names[str(f.relative_to(raw))],'photo changed '+str(f))
    view=root/'timeline/browse.json'
    if view.exists():require(outputs_match(root, load(view).get('sha'), ['Browse.html']),'viewer changed')
def reserve(root,spec):
    path=root/'instance.json'
    if path.exists():require(load(path)==spec,'inputs or revision changed, use a new batch')
    else:
        mutable(root)
        require(not any(p for p in root.iterdir() if p.name!='.runner.lock'),'batch is in use')
        save(path,spec)
def independent_diagnostics(root,grade):
    d=root/'diagnostics'
    link=root/'parent-diagnostics'
    if d.is_symlink():
        require(d.resolve()==(grade/'diagnostics').resolve(),'foreign reports')
        d.rename(link)
    if link.is_symlink():
        require(link.resolve()==(grade/'diagnostics').resolve() and not d.is_symlink(),'unexpected handover')
        d.mkdir(exist_ok=True)
        for p in link.iterdir():
            if p.name=='decisions.json':continue
            q=d/p.name
            if not q.is_symlink():require(not q.exists(),'existing diagnostic');q.symlink_to(p)
            require(q.resolve()==p.resolve(),'changed parent diagnostic')
def validate_request(a,root):
    if not a.building:return
    rows=load(root/'assembly/inventory.json')
    require(any(r['id']==a.building and r['cls']=='building' and r['status']!='candidate' for r in rows),'requested building absent from retained inventory')
    if (root/'agent/result.json').exists():
        require(load(root/'agent/result.json').get('id')==a.building,'select a new batch to edit a different subject')
def main():
    a=integrated.parser().parse_args()
    root,trial,pilot,raw,grade=setup(a)
    coarse=a.through in ['coarse','refined','audit']
    with exclusive(root,'runner'):
        spec=dict(site=a.id,batch=root.name,images=str(raw),pilot=trial,floor=grade.name,revision=revision())
        reserve(root,spec)
        signed=(root/'freeze.json').exists()
        phase='coarse' if coarse else a.through
        if signed:
            require((root/'review_version.json').is_file(),'unexpected frozen output')
            verify(root);verify_round(root)
        else:
            mutable(root)
            if not (root/'timeline/structure.json').is_file():
                subprocess.run(['bash',X/'outdoor.sh','--id',a.id,'--images',raw,'--pilot-batch',trial,'--batch',grade.name,'--through',phase],check=True,env=env())
                if not coarse:return
                product.step(root,'structure',['bash',X/'structure.sh',a.id,grade.name,root.name],
                    STRUCTURE_OUTPUTS)
            independent_diagnostics(root,grade)
            verify_round(root)
            product.step(root,'browse',[V,X/'scene_view.py',a.id,root.name],['Browse.html'])
        log('coarse',root/'assembly/Scene.blend','viewer',root/'Browse.html')
        if not coarse or a.through=='coarse':return
        validate_request(a,root)
        finish=clone(integrated,revision=revision,step=runstep).finish
        finish(root,a.id,raw,pilot,a.building,a.through)
        verify_round(root)
if __name__=='__main__':main()
