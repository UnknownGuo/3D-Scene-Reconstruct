"""Cross-run comparison of the semantic geometry, activation, scores and signed inputs.
Blender may serialise an absolute directory and save time. Verify each container against
its own digest, then compare mesh buffers, transforms, memberships and all EM payloads.
"""
from foundation import *
from collections import Counter
import argparse,csv
SLOTS=['runs/'+s for s in ['hall','tower','village','home']]+['batch/'+s for s in ['industrial','vineyard','village_farm','b_block','reservoir','plymouth']]
def check(slot,other):
    a=ROOT/slot
    b=other/slot if other else None
    def get(s):return load(a/s)
    raw=get('readback.json');view=get('readlayers.json');test=get('blender_check.json');em=get('rt/manifest.json')
    local=get('local_edit.json');scope=get('rt/gaps.json');rp=get('rt/load_check.json')
    need(test['sha256']==em['blend_sha256']==digest(a/'model.blend'),slot+' container changed')
    need(test['external_libraries']==0 and test['objects']==len(raw),'missing Blender dependencies or objects')
    need(local['restored']and local['em_candidates']==0,slot+' edit')
    need(scope['mode']=='mark_only'and not scope['closed_by_export'],'unknown gaps')
    need(set(em['objects'])==set(view[1]) and not rp['solver_calls']and not rp['merged'],'RT/02')
    need(sum(rp['source'].values())==rp['objects']==len(view[1]),'object counts')
    need(em['unit']=='m' and not(set(rp['source'])-{'observed','inferred'}),'source')
    new={k for k,v in raw.items() if v['status']=='development'}
    opt={k for k in new if raw[k]['variant']=='candidate'}
    need(all(raw[k]['source']=='inferred'for k in new),'fabricated provenance')
    need(opt==(set(view[8])if len(view)>7 else set())and not opt.intersection(set.union(*(set(s)for s in view[:7]))),'alternative visibility')
    # A supplied control directory is used only for locally generated receipts.
    for k,v in em['files'].items():
        path=(a/'rt'/k).resolve()
        need(path.is_relative_to((a/'rt').resolve())and digest(path)==v,'RT altered '+k)
    frames=get('job.json')['frames']
    allow={f['name'] for f in frames if f['role']=='modeling'}
    need(len(allow)==len(frames),'mixed upstream')
    if slot.startswith('runs/'):
        decisions=get('decision.json')
        need(decisions['development_ready']and all(decisions['checks'].values()),'failed pilot')
        used={r['raw']for r in get('frames.json')['frames']};edit_count=1
    else:
        used=set(get('consumed.json'));edit_count=len(local['edits'])
        for k,record in get('join.json').items():
            if record['main']:need(not record['issues'] and not record['reasons'],'unsafe 01')
            if record['alt']:need(not record['assembly'] and not record['issues'],'unsafe 08')
    need(used<=allow,'outside modeling set')
    vs={}
    if b:
        for rel in ['readback.npz','readback.json','readlayers.json','binding.json','rt/scene.xml','rt/faces.npz','rt/gaps.npz']:
            vs[rel]=digest(a/rel)==digest(b/rel)
        vs['rt manifest payloads']=em['files']==load(b/'rt/manifest.json')['files']
        if slot.startswith('runs/'):
            for name in ['decision.json','depth.json','cv/predictions.npz','coverage.npz']:
                vs[name]=digest(a/name)==digest(b/name)
        else:
            tests=get('display_book.json')['entries']
            vs['reopened camera scores']=tests==load(b/'display_book.json')['entries']
        need(all(vs.values()),(slot,'nonidentical control', [k for k,z in vs.items()if not z]))
    return dict(file=slot+'/model.blend',sha256=test['sha256'],readback=digest(a/'readback.npz'),layers=test['layers'],geometry_objects=len(raw),rendered_edits=edit_count,
       alternatives=len(opt),new_inferred=len(new),em_objects=rp['objects'],payloads=len(em['files']),modeling_frames=len(used),same_control=vs)
def run(other=None,partial=False):
    out={};refs={}
    for job in SLOTS:
        if partial and not (ROOT/job/'verified_rt.json').exists():continue
        out[job]=check(job,other)
        for path,h in load(ROOT/job/'binding.json').items():
            need(h==refs.setdefault(path,h),'conflicting registration')
        print('CHECK',job,len(out[job]['same_control']),flush=True)
    if partial:return
    for path,h in refs.items():need(digest(src(path))==h,'input changed '+path)
    result=load(ROOT/'result.json')
    need(result['verified'] and not result['independent_acceptance']and not result['promoted'],'result status')
    need(len(out)==len(SLOTS) and all(digest(ROOT/p)==sha for p,sha in load(ROOT/'code.sha256.json').items()),'code drift')
    if other:
        def book(base):
            x=load(base/'result.json')
            for scene in x['scenes'].values():scene.pop('sha256')
            return x
        need(book(other)==book(ROOT),'aggregate or per-scene differences')
        need(digest(other/'buildings.csv')==digest(ROOT/'buildings.csv'),'per-building differences')
    receipt=dict(files=out,total_immutable_inputs=len(refs),computed_in=ROOT.name,control=str(other) if other else None,
          all_geometry_scores_equal=bool(other),independent_acceptance=False)
    save(ROOT/'checks'/('cross_run.json' if other else 'delivery.json'),receipt)
    print('QA_COMPLETE',len(out),len(refs),'control',other,flush=True)
if __name__=='__main__':
    x=argparse.ArgumentParser();x.add_argument('--compare',type=Path);x.add_argument('--partial',action='store_true');args=x.parse_args()
    run(args.compare.resolve()if args.compare else None,args.partial)
