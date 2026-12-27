"""Final independent consistency checks for the paired private checkpoint."""
from foundation import *
from assessment import table,ROLES,CUTS
from collections import Counter
from cohort import W,BASE,EXP
import csv
def run(product):
    for f in ['baseline','round1','ablations','anchors','vault','vault2','vault3','wing5' if (W/'logs/wing5.exit').exists()else 'complete1','tree','assemble1']:
        need((W/'logs'/(f+'.exit')).read_text().strip()=='0','execution failed '+f)
    rec=load(W/'replay/checks/cross_run.json')
    need(rec['all_geometry_scores_equal']and len(rec['files'])==10 and rec['total_immutable_inputs']==177,'control')
    report=product/'assessment';rows=load(report/'rows.json');counts=Counter();proof={};groups=Counter()
    # Reconstruct all camera totals independently of the table generator.
    srcrows=list(csv.DictReader((ROOT/'buildings.csv').open(encoding='utf-8-sig')))
    original={(q['site'],q['id']):q for q in srcrows if q['role']=='building'}
    need(len(rows)==len(original)==180,'fixed building inventory')
    need(set(original)=={(q['site'],q['id'])for q in rows},'different identities')
    zone_lock=load(W/'meta/regions/locks.json');feature_lock=load(W/'meta/features/locks.json')
    for site in load(ROOT/'result.json')['scenes']:
        sc=product/'scenes'/site;native=load(sc/'native.json');lay=load(sc/'layout.json')
        need(digest(sc/'development.blend')==native['model_sha256']and native['restored']and native['radio_buffers_unchanged'],'damaged scene '+site)
        need(set(lay['radio'])==set(load(ROOT/'batch'/site/'readlayers.json')[1]),'02 membership changed')
        need(not set(lay['radio'])&set(lay['created']),'02 candidate crossing')
        need(len(lay['display_copies'])==sum(q['site']==site for q in rows),'common roofs not detached')
        proof[site]=dict(edits=len(native['edits']),preserved=native['original_unchanged'],detached=native['independent_roofs'],
            inspect=len(lay['inspect']),diagnostic=len(lay['diagnostic']),radio=native['radio_objects'],sha256=native['model_sha256'])
    gates=Counter();detail=[];sensitivity=Counter();repair=0;members=set();old_keys=[]
    for r in rows:
        s,k=r['site'],r['id'];orig=original[s,k];d=report/s/k
        before=ROOT/'batch'/s/'objects'/k;replay=W/'replay/batch'/s/'objects'/k
        for f in ['samples.npz','oof.npz','geometry.npz','adaptive/oof.npz']:
            if not(before/f).exists():continue
            need(digest(before/f)==digest(replay/f),('replay arrays',s,k,f));counts[f]+=1
        need(zone_lock['records'][s][k]==digest(W/'meta/regions'/s/k/'definition.json')and feature_lock[s+'/'+k]==digest(W/'meta/features'/s/k/'definition.json'),'mask changed')
        need(r['development01']=='prior_01'and r['radio02']=='prior_02','decision drift')
        if r['trial_status']=='measured':
            q=load(W/r['evidence']/'result.json')
            need(len(q['passes'])==4 and all(z['solid']for z in q['passes'])and sum(z['main']['n'] for z in q['passes'][:3])==r['n'],'fold coverage')
            need(bool(r['fail01']),'inconsistent eligibility')
            gates.update(r['fail01'])
            if r['inspect11']:
                need(r['regular'] and r['dep'] and not r['new_contact']and not r['review_block'],'inspection policy')
            for kind in ['regions','features']:
                stats0=load(d/(kind+'.json'))['detail']
                for name,z in stats0.items():
                    if kind=='features' and name in ['all','original']:continue
                    detail.append(dict(site=s,id=k,source=kind,region=name,**z['all'],status=z['status'],
                      folds=[(u['n'],u['miss'],u['median'],u['p90'])for u in z['folds']]))
                    need(sum(u['n'] for u in z['folds'])==z['all']['n'],'lost subregion cells')
        if r['high_group']=='high':groups['with' if r['old_candidate']else 'without']+=1
        f=load(d/'cameras.json')
        for role in ROLES:
            names=f[role]
            for control,key in [('old','frozen'),('main','main'),('on','old08')]:
                view=names[key]
                n=int(orig.get(role+'_'+control+'_rays')or 0)
                need(n==(view['n'] if view else 0),('camera denominators',s,k,role,key))
                for h in CUTS:
                    val=orig[role+'_'+control+'_'+str(h)]
                    # Archived table stores exact matching-ray counts.
                    if n and val:
                        actual=view['within'+str(h)]
                        need(int(val)==actual,('camera counts',s,k,key,val,actual))
            if names['frozen'] and names['frozen']['n']>0:
                for h in CUTS:
                    key='within'+str(h)
                    u=names['review11']
                    need(u['n']==u['hits']+u['missing']==names['main']['n']==names['frozen']['n'],'miss denominator')
                    need(u[key]>=names['frozen'][key] and u[key]>=names['main'][key],('regression',s,k,role,h))
                    if r['inspect11']and r['high_group']=='high':need(u[key]>=names['old10'][key],'protected display')
        if not r['old_candidate']:old_keys.append(r)
    need(len(old_keys)==108 and groups=={'without':23,'with':15},'protected groups')
    need(counts['samples.npz']==counts['geometry.npz']==counts['oof.npz']==180 and counts['adaptive/oof.npz']==58,'incomplete replay')
    need(sum(r['n']for r in rows)==682175 and sum(r['registered']for r in rows)==115,'sample drift')
    radio={}
    for folder in (product/'rt_sample').iterdir():
        if not folder.is_dir():continue
        meta=load(folder/'manifest.json');ack=load(folder/'load_check.json')
        need(ack['exact_positions'] and ack['exact_faces'] and ack['solver_calls']==0 and not meta['installed_to_02'],'RT boundary')
        radio[folder.name]=ack
    need(sum(v['radio'] for v in proof.values())==1464 and sum(v['detached']for v in proof.values())==180,'layer membership')
    need(len(radio)==3,'missing radio sample')
    table(report/'region_comparison.csv',detail)
    result=dict(replayed=counts,bindings=rec['total_immutable_inputs'],protected=groups,gates=gates,scenes=proof,rt=radio,
                n_regions=len(detail),fixed=180,independent_acceptance=False,software_complete=True)
    save(product/'verified.json',result);print('PHASE1_VERIFIED',counts,groups,len(detail),sum(v['objects']for v in radio.values()),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
