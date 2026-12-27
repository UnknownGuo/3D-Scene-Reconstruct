"""Freeze all scene-independent inputs before any unseen fit. Never fit from check or reserve."""
from coreio import *
W=Path(os.environ['W']); D=W/'meta/stage3'
def manifest(key):
    cfg=load(D/(key+'.json'))
    sources=[D/(key+'.json'),D/cfg['catalog'],W/'env.sh',W/'upgrade/setup.sh',W/'upgrade/fresh.sh',W/'upgrade/run_unseen.sh']
    for folder,ext in [(W/'src','.py'),(W/'upgrade/src','.py'),(W/'bin','.sh'),(Path(os.environ['B'])/'src','.py'),
                      (Path(os.environ['CORE']).parent,'.py'),(P/'outdoor','.py'),(P/'src','.py')]:
        sources.extend(f for f in folder.rglob('*'+ext)if f.is_file() and '__pycache__'not in f.parts and '.venv'not in f.parts)
    sources.extend([P/'src/dji_meta.py',Path(os.environ['B'])/'depth.so'])
    return {str(x):sha(x)for x in sorted(set(sources))}
def check_code(key):
    f=D/(key+'.lock.json');current=manifest(key);old=load(f)
    require(current==old['files'],('pre-registered source drift',[x for x in set(old['files'])|set(current) if current.get(x)!=old['files'].get(x)][:8]))
    return sha(f)
def freeze(key):
    from survey_entry import settings
    cfg,source,root=settings(key)
    require(cfg['scope']=='unseen' and not root.exists(),'initial exposure only')
    dev=W/'products/phase3/control_raw/detail/control_raw'
    require(load(dev/'native.json')['restored'] and load(dev/'native.json')['model_sha256']==sha(dev/'development.blend'),'development route not demonstrated')
    require((W/'survey/control_raw/v1/frozen_result.json').is_file(),'development first')
    f=D/(key+'.lock.json');require(not f.exists(),'preserve first lock')
    save(f,dict(files=manifest(key),utc=stamp(),model='RGB model only, first configuration, fixed folds, nominal 12.5/30 cm',
        screening='fresh.py development layers only, original coarse and radio remain unchanged',
        evaluation='all check photos after freeze, localization and visible edge support only, no model change; no reserve',
        comparison='retain every source object, separate inventory, converted masks, site check not absolute accuracy',
        config=cfg,source=source['source_type'],control_sha=sha(dev/'development.blend')))
    print('FROZEN',check_code(key),len(load(f)['files']))
if __name__=='__main__':freeze(sys.argv[1])
