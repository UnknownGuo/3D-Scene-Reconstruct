"""Freeze first-pass and selected deliverables on all external sets before any public photo check."""
from coreio import *
from lock_scene import verify,lock
from ingest import verified
from observation import Scene
from product import provenance
from collections import Counter
import sqlite3
def provenance_check(src):
    recipe=load(src/'baking/texture.json')
    with np.load(src/'baking/atlas_source.npz') as pack:
        ids=pack['source'];how=pack['method']
    require(ids.shape==how.shape==(recipe['height'],recipe['width']) and np.isin(how,[0,1,2]).all(),'provenance shape')
    require(np.array_equal(ids>=0,how==1),'texture provenance')
    views=recipe['views']
    require(ids.max()<len(views),'unknown source id')
    hist=np.bincount(ids[ids>=0],minlength=len(views))
    require(list(hist)==[t['chosen'] for t in views],'chosen texels disagree')
    return views
def check_agent(root,training,registered):
    folder=root/'agent';result=load(folder/'result.json')
    identity=load(folder/'input.json')
    engine=load(folder/'engine.json')
    require(identity['source']==load(root/'source.json')['digest'] and identity['coarse']==sha(root/'assembly/Scene.blend'),'foreign run')
    require(engine['revision']==load(X/'models/Qwen3-VL-4B-Instruct/PINNED.json')['revision'],'model revision')
    records=sorted((folder/'steps').glob('*.json'))
    choices={};failures=[];peak=0;sec=0
    for f in records:
        v=load(f)
        require(v['inputs'] and all(Path(n).name==n and sha(f.parent/n)==h for n,h in v['inputs'].items()),'changed observation')
        peak=max(peak,float(v['MiB']));sec+=float(v['elapsed'])
        if v['decision'] is None:
            failures.append(f.name);continue
        require(v['decision']['tool'] in v['allowed'] and v['step'] not in choices,'invalid action')
        choices[v['step']]=dict(stage=v['name'],tool=v['decision']['tool'])
    require(len(choices)>0 and sorted(choices)==list(range(1,len(choices)+1)),'incomplete decisions')
    info=dict(status=result['status'],engine=engine['model'],maxMiB=peak,seconds=sec,calls=list(choices.values()),invalid_answers=failures)
    if result['status']=='abstain':
        require(not (folder/'Building.blend').exists(),'unexpected asset')
        return info
    p=load(folder/'decision.json');trace=load(folder/'trace.json')
    require(p['trace_sha']==sha(folder/'trace.json') and result['decision_sha']==sha(folder/'decision.json'),'unbound decision')
    require(p['id']==result['id'] and p['id'] in identity['candidate_ids'],'foreign id')
    require(p['coarse_sha']==sha(root/'assembly/Scene.blend'),'coarse mismatch')
    require(all(t.get('safety_gate')!=False for t in trace if t['action']=='commit'),'overruled failed safety gate')
    require(result['asset']['original_preserved'] and result['asset']['edit_reopen'] and result['asset']['sha256']==sha(folder/'Building.blend'),'bad single asset')
    approved=set(p['model_crops']);test=set(p['internal_review']);rgb=set(p['atlas_views'])
    require(test and (approved|test|rgb)<=registered and not test&(approved|rgb),'mixed review')
    if rgb:
        allviews=provenance_check(folder)
        require(all(v['name'] in registered-test and v['input']==training[v['name']]['sha256'] for v in allviews),'review used in texture')
        require({v['name'] for v in allviews if v['chosen']}==rgb,'texture list')
    panels=load(folder/'final/body.json')['details'].get('panels',[])
    require(len(panels)==p['panels'] and all(len(set(v['views']))>=2 and set(v['views'])<=registered-test for v in panels),'unsupported panel')
    if result['status']=='accepted':
        require(trace[-1]['tool']=='final' and trace[-1]['action']=='commit','uncommitted final')
        placement=load(root/'context/placement.json')
        require(placement['target']==p['id'] and placement['sha']==sha(root/'context/Context.blend') and placement['source']==sha(folder/'Building.blend') and placement['others_checked']+1==load(root/'assembly/qa.json')['objects'],'context incomplete')
        require(set(load(root/'context/Context.ui.json'))=={'0','1','2'},'context workspaces')
    return dict(info,id=result['id'],texture_views=len(rgb),internal_checks=len(test),panels=len(panels),embeddings='local')
def baseline(root):
    out=root/'assembly';qa=load(out/'qa.json')
    require(not qa['errors'] and qa['sha']==sha(out/'Scene.blend'),'unchecked scene')
    return {n:sha(root/n) for n in ['assembly/Scene.blend','assembly/qa.json','assembly/Scene.ui.json','assembly/scene.png','assembly/overhead.png','assembly/Scene0.png','assembly/inventory.json','assembly/land.npz','assembly/solids.npz','assembly/render.npz','diagnostics/health.json','map/water.npz','map/semantic_votes.npz','geometry/survey.json','source.json','models.json','alignment.json','semantic.json','depth.json','fusion.json']}
def inspect(key,batch,complete=True):
    root=path_for(key,batch);base=path_for(key)
    src,seq=verified(root);q=Scene(root,check=True)
    require(src==load(base/'source.json'),'mismatched frame ledger')
    training={t['name']:t for t in seq}
    registered=set(q.names)
    queries=[t for t in src['files'] if t['role']=='check']
    require(not {t['name'] for t in queries}&set(training) and not {t['sha256'] for t in queries}&{t['sha256'] for t in seq},'held data used')
    master=load(U/key/'verified.json');release=load(X/'sources.json')[key]
    require(master['n']==len(src['files'])==release[5] and src['root']==str(U/key/'images') and master['sha256']==release[4],'external sources')
    require({r['rel_path']:r['sha256'] for r in src['files']}=={r['file']:r['sha256'] for r in master['files']},'external manifest')
    require(len({r['sha256'] for r in seq})==len(seq),'duplicate training')
    with sqlite3.connect('file:'+str(root/'matches.db')+'?mode=ro&immutable=1',uri=True) as db:
        images={a for a, in db.execute('select name from images')}
    require(images==set(training),'feature set')
    require(set(load(root/'assembly/domain.json')['views'])==registered,'assembly set')
    require(all(set(t['frames'])<=registered for t in load(root/'assembly/inventory.json')),'foreign object support')
    mask=load(root/'masks/binding.json')
    require(set(mask['names'])==registered and set(q.semantic['frames'][j]['name'] for j in range(len(q.semantic['frames'])))==registered,'segmentation coverage')
    for t in load(root/'depth.json')['frames']:
        require(t['n_sha']==sha(root/'mvs/stereo/normal_maps'/(t['name']+'.geometric.bin')),'normals changed')
    info=dict(site=key,batch=batch,total=len(src['files']),model=len(seq),registered=len(registered),queries=len(queries),counts=Counter(t['role'] for t in src['files']),source=src['digest'],input=master['sha256'],preliminary=baseline(base),final=baseline(root))
    if complete:info['agent']=check_agent(root,training,registered)
    log('inspected',key,batch,info['counts'],len(registered),'agents',complete)
    return info
def confirm(path):
    m=load(path)
    for key,row in m['sites'].items():
        root=path_for(key,row['batch'])
        require(baseline(path_for(key))==row['preliminary'] and baseline(root)==row['final'],'asset drift')
        require(fingerprint(verify(root)['release'])==row['frozen'],'wrong selected version')
    return m
def seal(name,sites):
    require(set(sites)==set(load(X/'sources.json')) and re.fullmatch('[A-Za-z0-9_]+',name),'supply all three pilot identities')
    dest=X/'witnessed'/(name+'.json')
    if dest.exists():return confirm(dest)
    require(all(not (path_for(k,s)/'evaluation').exists() for k,s in sites.items()),'audit already opened')
    result={k:inspect(k,s) for k,s in sites.items()}
    for key,run in sites.items():
        p=path_for(key,run)
        with exclusive(p,'freeze'):result[key]['frozen']=fingerprint(lock(p)['release'])
    record=dict(when=stamp(),sites=result,sources=provenance(),protocol=sha(X/'QA_PROTOCOL.md'),witness=sha(__file__))
    save(dest,record)
    log('all three sets locked before query',name,sha(dest))
    return confirm(dest)
if __name__=='__main__':
    action=sys.argv[1]
    if action=='inputs':inspect(sys.argv[2],sys.argv[3],False)
    elif action=='agent':inspect(sys.argv[2],sys.argv[3])
    elif action=='freeze':seal(sys.argv[2],dict(r.split('=',1) for r in sys.argv[3:]))
    elif action=='confirm':confirm(X/'witnessed'/(sys.argv[2]+'.json'))
    else:raise ValueError('unknown witness request')
