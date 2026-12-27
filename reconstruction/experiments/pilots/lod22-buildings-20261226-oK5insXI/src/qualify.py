from foundation import *
def check():
    cases={k:load(ROOT/'runs'/k/'decision.json')for k in ['hall','tower','village','home']}
    for k,q in cases.items():
        p=ROOT/'runs'/k
        need(q['development_ready'] and all(q['checks'].values()) and not q['independent_acceptance'],k)
        ev=load(p/'evidence.json');cv=load(p/'cv.json')
        need(digest(p/'model.blend')==ev['blender']['sha256']==load(p/'rt/manifest.json')['blend_sha256'],'pilot hash')
        need(ev['rt']['loaded_mesh_buffers_exact']and ev['rt']['solver_calls']==0,'pilot mesh export')
        need(cv['scores']['main']['n']==sum(f['n_test']for f in cv['folds']),'OOF denominator')
        if k!='hall':
            x=load(p/'coverage.json')['boundary_audit']
            need(not any(x['contacts'].values())and x['geometry']['closed'],'candidate unit')
        print(k,q['target'],len(q['checks']),cv['scores']['main']['p90'],cv['all_coarse_pass'],flush=True)
    save(ROOT/'four.json',dict(pilots=cases,development_only=True,transfer_experiment=True,promoted=False))
if __name__=='__main__':check()
