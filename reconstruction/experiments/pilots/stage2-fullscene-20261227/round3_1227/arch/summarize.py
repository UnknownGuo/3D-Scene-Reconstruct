from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def summary(approved=False):
    subdir,logs,replay,entry=('approved','release_','approved_replay','apply.py') if approved else ('plans','audit_','replay','proposal.py')
    output=dict(sites={},all=Counter(),shell_materials_before=Counter(),shell_materials_after=Counter(),parts_before=Counter(),parts_after=Counter(),
                segment_counts_before=Counter(),segment_counts_after=Counter(),d5_fallback=Counter(),old_detail=Counter(),rejects=Counter(),new_materials=Counter(),
                d5_superseded=Counter(),island_cases=[],new_panes_by_parent=Counter(),by_site_changes={})
    for path in sorted((D/subdir).glob('*.json')):
        site=path.stem;plan=json.loads(path.read_text());audit=D/f'{logs}{site}.json'
        row=json.loads(audit.read_text());b=row['buildings'];receipt=row['receipt'];fixed=receipt['finish']
        assert row['sha']==sha(D/entry) and receipt['plan_sha256']==sha(path)==sha(D/replay/path.name)
        assert set(b)==set(plan['buildings']) and row['cold_verified']==2*(len(b)+len(plan['extras']))
        count=Counter(withheld=len(plan.get('withheld',[])),buildings=len(b),faces=sum(x['faces']for x in b.values()),islands=len(row['roof_islands']),islands_after=len(row['roof_after']),
                      island_buildings=len(set(x[0]for x in row['roof_islands'])),island_m2=sum(x[3] for x in row['roof_islands']),
                      visual_before=len(row['visual_before']),visual_after=len(row['visual_after']),cap_patches=len(fixed),cap_faces=sum(len(r['faces'])for r in fixed),
                      cap_m2=sum(r['area_m2']for r in fixed),unchanged_neighbours=row['unaffected_objects'],unchanged_neighbour_meshes=row['unaffected_meshes'],
                      changed_segments=len(plan['changes']),changed_faces=sum(len(r['faces'])for r in plan['changes']),new_panes=len(plan['extras']),
                      pane_area_m2=sum(x['area_m2']for x in receipt['extras']),new_pane_buildings=len({x['parent']for x in receipt['extras']}),
                      changed_shells=len({x['id']for x in plan['changes']}),cold_verified=row['cold_verified'])
        output['island_cases'].extend([[site,*a]for a in row['roof_islands']])
        output['by_site_changes'][site]=[(x['id'],x['group'],x['material'],len(x['faces']),x['area_m2'])for x in plan['changes']]
        for r in plan['changes']:output['new_materials'][r['material']]+=r['area_m2']
        for x in plan['extras']:output['new_panes_by_parent'][site+'/'+x['parent']]+=1
        for k,rec in b.items():
            extras=rec['extras'];afterextras=extras+[x['kind'] for x in plan['extras']if x['parent']==k]
            count['extras_before']+=len(extras);count['extras_after']+=len(afterextras)
            output['parts_before'].update(extras);output['parts_after'].update(afterextras);output['rejects'].update(rec['rejected'])
            colors={v[0] for v in rec['segments'].values()};after=set(rec['after'])
            for when,mat,parts in [('before',colors,extras),('after',after,afterextras)]:
                output['shell_materials_'+when].update(mat)
                count['shell_'+when]+=bool(mat-{'concrete'});count['with_parts_'+when]+=bool(parts)
                count['covered_'+when]+=bool(mat-{'concrete'} or parts)
            count['segments']+=len(rec['segments'])
            changes={x['role']+'/'+str(x['group']):x['material'] for x in plan['changes']if x['id']==k}
            for key,(mat,n,area,reason,hits,detail) in rec['segments'].items():
                role=key.split('/')[0];new=changes.get(key,mat)
                output['segment_counts_before'][role+'/'+mat]+=1;output['segment_counts_after'][role+'/'+new]+=1
                if role not in {'wall','roof','skylight','arch'}:continue
                count['envelope_segments']+=1;count['envelope_m2']+=area
                if mat=='concrete':output['d5_fallback'][reason]+=1
                else:count['typed_before']+=1;count['typed_m2_before']+=area
                if new!='concrete':count['typed_after']+=1;count['typed_m2_after']+=area
                if reason=='D5 physical5 backing':output['d5_superseded'][site+'/'+k]+=1
                output['old_detail'][detail if isinstance(detail,str)else 'had part']+=1
        output['sites'][site]=count;output['all'].update(count)
    return output