"""Read models, selection, identities, thresholds, sources and camera transitions independently."""
from topology_base import *
from assembly2 import locked
from ownership import pair
import csv,re
def run():
    lock=locked(P2);D=P2/'assessment';r=load(D/'rows.json');cases={};sites=load(ROOT/'result.json')['scenes']
    sig=load(META/'pinned.json')
    for key,f in sig['files'].items():need(digest(IN/key)==f,'pin mismatch '+key)
    need(sig['snapshot']==load(D/'locked.json')['parent'],'conflicting parent')
    proof={};changes=[];tr=[];suspect=[];prot=[];flags=[];group=Counter()
    for s in sites:
        p=P2/'scenes'/s
        n=load(p/'native.json');prior=load(IN/'scenes'/s/'native.json')
        need(n['model_sha256']==digest(p/'development.blend') and n['radio_buffers_unchanged']and n['restored'],'native output')
        need(all(n['layers'][k]==v for k,v in prior['layers'].items()),'lost parent view')
        laid=load(p/'review13_check.json')
        need(laid['locked']==lock and laid['restored']and not any(laid['contacts'].values()),'reopened changes')
        old=control(s);state=load(D/s/'state.json')
        proof[s]=dict(changed=len(state['selected']),candidates=len(state['diagnostics']),retained=n['original_unchanged'],radio=n['radio_objects'],sha256=n['model_sha256'],
           prior_visible_sets=laid['old_layers'],local_edits=len(n['edits']),prior_native_buffers=laid['old_buffers'],new_buffers=laid['geometry_buffers'])
        joint=load(P2/'analysis/joint'/s/'result.json')
        need(lock==joint['locked']and all(not q['failed'] for q in joint['records'].values()),'joint guard')
        proof[s]['joint']=len(joint['records'])
        idx=load(P2/'analysis/identity'/s/'checks.json');group.update([entry['decision']for entry in idx['neighbours']])
        need(set(idx['inside'])==set(old),'skipped subdivision scan')
        for k,status in old.items():
            need(state['identity']['before_to_after'][k]==state['identity']['after_to_before'][k]==[k],'incorrect relation')
            info=load(D/s/(k+'.json'));a=info['row'];cam=info['cameras'];cases[s,k]=cam
            need(a['applied']==(k in state['selected'])and (not a['splits']),'split lost or proposal changed')
            oldc=selected_inputs(s,k)
            if a['protected']and state['selected']:need(k in joint['records'],'protected neighbour uninspected')
            if a['applied']:
                change=state['selected'][k]
                need(change['geometry_sha256']==digest(P2/change['artifact']/'geometry.npz'),'unbound vertices')
                e=load(P2/change['evidence']/'result.json');u=e['variants'][e['choice']]
                need(not u['contacts'] and u['regular'] and not u['check']['failed'],'geometry/score changed')
                alt=load(P2/change['evidence']/'outline.json')
                need(.48<=e['iou']<=.993 and e['extent_delta']['primary']>0 and e['extent_delta']['review']>=0 and e['road']==0,'bad footprint')
                need(alt['neighboring_footprint_overlap']<=1e-7 and a['has_fixed_variant'],'overlap or missing ablation')
                g=load(P2/change['artifact']/'source.json')
                if a['mode']=='fixed':need(g['origin']['max_difference_m']<.001,'fixed branch moved elevation')
                changes.append(dict(site=s,id=k,mode=a['mode'],tag=change['tag'],iou=change['iou'],gained_m2=change['gain'],lost_m2=change['loss'],
                  old=cam['review']['review11']['pct30'],regional=cam['review']['shadow_fixed']['pct30'],selected=cam['review']['review13']['pct30'],
                  review_gain30=a['review_gain30'],protected=a['protected'],source=change['artifact']))
            for role in ROLES:
                q=cam[role];b=q['review11'];g=q['review13']
                need(b==oldc[role]['review11'] and q['main']==oldc[role]['main']and q['frozen']==oldc[role]['frozen'],'baseline mismatch')
                if not a['applied']:need(g==b,'non-target changes')
                if not g:need(b is None,'missing source');continue
                need(b['n']==g['n']==g['missing']+g['hits'],'denominator changed')
                for h in CUTS:
                    key='within'+str(h)
                    need(g[key]>=max(q[w][key]for w in ('main','frozen','review11')),'score regression')
                    if a['applied']and a['protected']:need(g[key]>=q['old10'][key],'protected historical leverage')
            if a['protected']:prot.append(a)
        if state['selected']:
            records=load(D/s/'transitions.json')
            need(records['locked']==lock,'transition inputs')
            for p in records['rows']:
                c=cases[s,p['id']][p['role']]
                need(p['new_misses']-p['returned']==c['review13']['missing']-c['review11']['missing'],'miss displacement')
                need(p['gain30']-p['loss30']==c['review13']['within30']-c['review11']['within30'],'threshold migration')
                tr.append(p)
        for item in state['diagnostics']:
            m=load(P2/item['source']);need(m['status']=='diagnostic','incorrect status')
            if item['type']=='accessory':
                initial=load(P2/'proposals/suspects'/s/item['id']/'result.json')
                need(not m['independent_identity_confirmed'] and m['road_floor_intersection']==0,'unestablished ownership or road')
                suspect.append(dict(site=s,id=item['id'],initial_roof_support=initial['roof_confirmed'],upright_sides=initial['wall_count'],initial_road_cells=initial['road_direct'],
                    initial_p90=initial['p90'],final_road_floor=m['road_floor_intersection'],final_road_roof=m['road_roof_intersection'],issues=m['flags'],recovered=False))
    need(len(cases)==len(r)==180 and len(prot)==38 and len(changes)==len(tr)//2,'missing cases')
    need(len(suspect)==4 and len(group)>0,'inventory diagnostic')
    for rec in load(D/'comparisons.json'):
        inp=[c[rec['role']][rec['mode']]for (s,k),c in cases.items() if s==rec['site']or rec['site']=='all']
        valid=[q for q in inp if q and q['n']>0];key='within'+str(rec['cm'])
        need(len(inp)==rec['n_all'] and len(valid)==rec['n_valid'],'wrong cases')
        need(rec['hits']==sum(q[key]for q in valid) and rec['pixels']==sum(q['n']for q in valid)and rec['missed']==sum(q['missing']for q in valid),'population')
        if valid:
            need(abs(rec['equal_pct']-100*sum(q[key]/q['n'] for q in valid)/len(valid))<.0000001,'macro')
            need(abs(rec['weighted_pct']-100*rec['hits']/rec['pixels'])<.0000001,'micro')
    ext=load(D/'external/results.json')
    need(ext['locked']==lock and ext['unknown_original_ids']==93,'external cohort')
    for score in ext['variants']:
        matches=score['pairs'];n=score['paired']
        need(len({m[0]for m in matches})==len({m[1]for m in matches})==len(matches)==n,'not one-to-one')
        need(n+len(score['unmatched_reference'])==score['reference'] and n+len(score['unmatched_hypotheses'])==score['predictions'],'unreported unmatched')
    table(D/'applied.csv',changes);table(D/'ray_transitions.csv',tr);table(D/'unresolved_objects.csv',suspect)
    costs={}
    for key in ['identity','extent','entry','opening','suspects','accessory','neighbours','recession','choose2','joint','assemble2','reference2','figures2','transitions','tests2']:
        need((W/'logs'/(key+'.exit')).read_text().strip()=='0','process failed '+key)
        txt=(W/'logs'/(key+'.log')).read_text()
        t=re.search(r'Elapsed \(wall clock\) time .*?:\s+([\d:.]+)\s*$',txt,re.M)
        m=re.search(r'Maximum resident set size \(kbytes\):\s+(\d+)',txt)
        if t and m:
            sec=sum(60**i*float(v)for i,v in enumerate(t[1].split(':')[::-1]))
            costs[key]=dict(wall_s=sec,maxrss_kb=int(m[1]))
    table(D/'cost.csv',[dict(task=k,**v)for k,v in costs.items()])
    verification=dict(stage=2,scope='private inspection copy only',locked=lock,sites=proof,registered=180,paired_ids=178,valid_pixels=54892806,
      changed=len(changes),branch=Counter(c['mode']for c in changes),protect=Counter(c['protected']for c in prot),
      protection_changes=[c['site']+'/'+c['id']for c in prot if c['applied']],neighbour_outcomes=group,split=0,merged=0,added=0,eligible01=0,updated02=0,
      review_transitions={k:sum(v[k]for v in tr if v['role']=='review')for k in ['new_misses','returned','from_30','from_80','from_outside80','gain30','loss30']},
      attempts_initial=sum(bool(z['first_eligible'])for z in r),attempts_secondary=sum(bool(z['second_eligible'])for z in r),
      input_digests=len(sig['files']),task_cost=costs,formal_acceptance=False)
    save(P2/'verified.json',verification);print('VERIFIED',verification['changed'],verification['branch'],verification['protect'],verification['review_transitions'],len(costs))
if __name__=='__main__':run()
