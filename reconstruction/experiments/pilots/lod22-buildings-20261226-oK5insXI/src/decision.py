"""Read back final development evidence. Do not confuse an experiment with a coarse release admission."""
from foundation import *
def decide():
    c,j,A=runtime();k=c['target'];R=load('fit.json');cv=load('cv.json');folds=cv['folds']
    ev=load('evidence.json');depth=load('depth.json')['summary'];cover=load('coverage.json');views=load('cuts.json')
    before=ev['prior'];after=ev['after']
    alt=cover['boundary_audit'];ref=cover['reference_grid']['review']
    compare={role:{s:round(model[s]['pct30']-model['coarse']['pct30'],6)for s in ['main','boundary']}for role,model in depth.items()}
    checks={
        'upstream':ev['immutable_upstream'] and ev['blender']['sha256']==digest('model.blend'),
        'spatial_folds':sum(r['n_test']for r in folds)==len(A['U'])==cv['scores']['main']['n'] and {r['fold']for r in folds}=={0,1,2},
        'roof_family':all(r['kind']==R['kind'] for r in folds),
        'same_error_limits':all(r['main_scores']['main']['median']<=.125 and r['main_scores']['main']['p90']<=.30 for r in folds),
        'paired_p90':cv['scores']['main']['p90']<cv['scores']['paired']['p90'],
        'screen_preserved':digest(CORE/'profiles.py')==cv['screen_sha'] and all(r['screen']['ok']==(not r['screen']['reject'])for r in folds),
        'development_depth':any(all(res[variant]>0 for res in compare.values()) for variant in ('main','boundary')),
        'orthogonal_sections':{v['axis'] for v in views if v['n_hits']==v['n_profile'] and v['n_depth']>0}=={'U','V'},
        'same_boundary_no_new_conflict':all(q['shell']['closed'] and q['self_pairs']==0 and all(q[a]<=before[s][a]for a in before[s]) for s,q in after.items()),
        'isolated_boundary_unit':alt['candidate_only'] and not alt['em'] and alt['geometry']['closed'] and not any(alt['contacts'].values()),
        'adjacent_structure':ref['candidate']['balanced']>=ref['fixed']['balanced'] and load('proposal.json')['intersection_direct_road']==0,
        'local_edit':ev['edit']['vertices_moved']>0 and ev['edit']['outside_vertices_changed']==0 and ev['edit']['em_candidates']==0,
        'em_reloaded':ev['rt']['loaded_mesh_buffers_exact'] and not ev['rt']['solver_calls']}
    issues={str(r['fold']):r['screen']['reject'] for r in folds}
    save('decision.json',dict(target=k,development_ready=all(checks.values()),checks=checks,independent_acceptance=False,
       release_admitted=False,existing_coarse_screen=cv['all_coarse_pass'],screen_issues=issues,
       delta_depth30_pp=compare,retained_conflicts=before,
       scope='Eligible only for an isolated, non-promoting transfer experiment. Older screen decisions, unsupported extents, local losses and branch differences remain in the record.'))
    print(k,'READY FOR DEVELOPMENT',all(checks.values()),'original coarse screen',cv['all_coarse_pass'],[x for x,v in checks.items() if not v],flush=True)
    need(all(checks.values()),'four-pilot review required')
if __name__=='__main__':decide()
