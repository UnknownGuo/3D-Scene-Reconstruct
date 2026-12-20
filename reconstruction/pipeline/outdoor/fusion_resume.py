"""Run COLMAP with read-only mapped planes and publish with the existing dense.py checks."""
from coreio import *
from fusion_probe import invoke, binary
from fusion_storage import ready
from lock_scene import mutable


def approved(result,program):
    require(result['identical'],'failed comparison')
    trial=result['tests']
    require(trial['original']['binary']==sha(COL) and trial['mapped']['binary']==sha(program),'driver changed')
    require(trial['original']['output']==trial['mapped']['output'],'different outputs')
    require(trial['original']['output']['points']>0,'empty comparison')
    return trial['original']['output']


def repeat(site,batch,control,build,name):
    """Recheck a different memory profile against the same native single-worker output."""
    root=path_for(site,batch)
    engine=binary(build)
    require(all(re.fullmatch(r'[a-zA-Z0-9_-]+',s) for s in [control,name]),'trial labels')
    source=X/'checks'/site/control
    test=load(source/'comparison.json')
    require(test['identical'] and test['scope']=='whole registered set' and test['source']==sha(root/'depth.json'),'unverified reference')
    old=test['tests']['original']
    require(old['binary']==sha(COL) and old['output']['cloud']==sha(source/'original.ply') and
            old['output']['visibility']==sha(source/'original.ply.vis'),'changed control')
    require(sha(root/'mvs/stereo/fusion.cfg')==test['config'],'different cameras')
    dest=X/'checks'/site/name
    dest.mkdir(exist_ok=False)
    cmd,info=invoke(engine,root/'mvs',dest/'mapped.ply',dest/'mapped.log')
    test.update(identical=old['output']==info,executed=stamp(),code=sha(__file__),reference=sha(source/'comparison.json'))
    test['tests']['mapped']=dict(command=cmd,binary=sha(engine),output=info)
    save(dest/'comparison.json',test)
    approved(test,engine)
    log('identical to native on full control',info['cameras'],info['points'])


def execute(site,batch,stage,build,label,*receipts):
    root=path_for(site,batch)
    require(re.fullmatch('[a-zA-Z0-9_-]+',label),'attempt label')
    with exclusive(root,'dense'):
        mutable(root)
        where=ready(root,stage)
        engine=binary(build)
        controls={}
        for rec in receipts:
            p=X/'checks'/rec/'comparison.json'
            require(p.resolve()==p and p.is_relative_to(X/'checks'),'receipt path')
            proof=load(p)
            info=approved(proof,engine)
            controls[rec]=dict(sha=sha(p),set=proof['model'],scope=proof['scope'],info=info)
        require(any(t['set']==site for t in controls.values()),'verify a training subset on this input first')
        dev=root/'mvs'
        final=dev/'fused.ply'
        visibility=dev/'fused.ply.vis'
        require(not any(p.exists()for p in (final,visibility,root/'fusion.json')),'do not replace previous output')
        out=root/'restart'/label
        out.mkdir(parents=True,exist_ok=False)
        proof=dict(time=stamp(),algorithm='COLMAP 3.12.6 cached stereo_fusion (geometric), memory-mapped input, same-order worker',
                   control=controls,staging=sha(where/'ready.json'),inputs=sha(where/'inputs.json'),
                   program=sha(engine),built=sha(engine.parent/'verified.json'),driver=sha(__file__),interface=sha(X/'fusion_probe.py'),
                   plan=sha(root/'dense_plan.json'),depth=sha(root/'depth.json'))
        save(out/'start.json',proof)
        tmp=out/'output.part.ply'
        q,info=invoke(engine,where/'mvs',tmp,out/'fusion.log')
        require(info['cameras']==len(load(root/'depth.json')['frames']),'incomplete fusion')
        require(proof['plan']==sha(root/'dense_plan.json') and proof['depth']==sha(root/'depth.json'),'changed geometry')
        require(proof['inputs']==sha(ready(root,stage)/'inputs.json'),'different inputs')
        require(proof['program']==sha(binary(build)),'changed build')
        save(out/'validated.json',dict(cloud=info,run=q,manifest=sha(out/'start.json')))
        mutable(root)
        require(not final.exists() and not visibility.exists(),'parallel export')
        tmp.rename(final)
        Path(str(tmp)+'.vis').rename(visibility)
        require(info['cloud']==sha(final) and info['visibility']==sha(visibility),'handoff changed')
        save(root/'fusion.json',dict(params=proof['plan'],points=info['points'],cloud=info['cloud'],
             visibility=info['visibility'],execution=q,storage=proof,report=sha(out/'validated.json')))
        log('all calibrated views fused',info)


if __name__=='__main__':
    {'repeat':repeat,'execute':execute}[sys.argv[1]](*sys.argv[2:])
