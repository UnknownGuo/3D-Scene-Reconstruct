"""Development transition check for the repeated-bay pilot. No independent acceptance is claimed."""
from foundation import *
def gate():
    c,j,A=runtime();R=load('fit.json');cv=load('cv.json');ev=load('evidence.json')
    depth=load('depth.json')['summary'];views=load('cuts.json')
    q=ev['after'];f=cv['folds']
    # Check every OOF fold including hard pixels / first-return objects, not just the successful runs.
    checks={
        'baseline_intact':ev['immutable_upstream'] and digest('model.blend')==ev['blender']['sha256'],
        'unmodified_continuous_screen':cv['all_coarse_pass'] and all(not a['screen']['reject'] for a in f) and cv['screen_sha']==digest(CORE/'profiles.py'),
        'three_way_split':len(f)==3 and sum(a['n_test'] for a in f)==len(A['U'])==cv['scores']['main']['n'],
        'consistent_structure':all(len(R['troughs'])-1==a['parallel_runs'] and len(R['parts'])==sum(a['component_counts'].values()) for a in f),
        'mesh_precision':all(a['main_scores']['main']['median']<=.125 and a['main_scores']['main']['p90']<=.30 and a['main_scores']['main']['p90']<a['main_scores']['flat']['p90'] for a in f),
        'per_bay_vs_flat':all(b['main']['p90']<b['flat']['p90'] and b['main']['median']<b['flat']['median'] for b in cv['bands'].values()),
        'depth_improved':all(a['depth']['agree']>=.70*a['depth']['n'] and a['depth']['n']>=5 for a in f) and all(r['main']['pct30']>r['coarse']['pct30'] for r in depth.values()),
        'two_sections':len({v['axis'] for v in views if v['n_hits']==v['n_profile'] and v['n_depth']>0})==2,
        'clean_shell':all(row['shell']['closed'] and row['self_pairs']==row['neighbours']==0 for row in q.values()),
        'local_edit':ev['edit']['vertices_moved']>0 and ev['edit']['outside_vertices_changed']==0,
        'preserved_seam_and_walls':ev['display_contact']['closed'] and ev['lower_wall_evidence']['behind_m']==0 and ev['lower_wall_evidence']['conflict_m']==0 and q['display']['wall_ground']==0,
        'source_and_rt':ev['edit']['em_candidates']==0 and ev['rt']['loaded_mesh_buffers_exact'] and q['em']['wall_ground']<=ev['prior']['em']['wall_ground']}
    save('decision.json',dict(target=c['target'],development_ready=all(checks.values()),checks=checks,
         independent_acceptance=False,notes=['Applies to observable LoD2–LoD2.2 only. Full candidate completeness is reported separately.',
         'Not an LoD3 equipment model. Report band-level tails, unresolved lower walls and inherited EM-ground intersections.']))
    print(checks);need(all(checks.values()),'review failure')
if __name__=='__main__':gate()
