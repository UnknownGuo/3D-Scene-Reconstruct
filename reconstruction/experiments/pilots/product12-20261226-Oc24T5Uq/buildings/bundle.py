"""Produce small, verifiable building-level engineering receipts. All inputs read-only."""
from trials import *
from seat import closure
from pathlib import Path
import itertools
def direct(q):
    # Independently use the archived face-group labels, not coherent()'s regrouping.
    v,f=q['v'],q['f']
    g=q['groups'];names=q['meta']['group_names'];ans={}
    for role,prefix in [('roof',('roof','skylight')),('wall',('wall','pillar'))]:
        bad=[];n=0;single=0;max0=max1=0.
        for num,name in names.items():
            if not name.startswith(prefix):continue
            hit=f[g==int(num)];n+=1
            if len(hit)==1:single+=1;continue
            p=v[np.unique(hit)];errors=[]
            for pts in (p,f32(p)):
                y=pts-pts.mean(0);a=np.linalg.svd(y,full_matrices=False)[2][-1]
                errors.append(float(np.abs(y@a).max()))
            max0=max(max0,errors[0]);max1=max(max1,errors[1])
            if max(errors)>.001:bad.append(dict(group=name,f64=errors[0],f32=errors[1]))
        ans[role]=dict(groups=n,single=single,max_m=max0,max_f32_m=max1,n_bad=len(bad),bad=bad)
    return ans
def release_audit(dst,root,absolute,patches):
    ledger=[];totals={};seen={}
    for s in SITES:
        t=Terrain(s);before=inventory(s);after=inventory(s,M/'final4h/lod22')
        for kind,data in [('base',before),('lod22',after)]:
            idx=load(M/'final4h'/kind/s/'ready.json')
            need(idx['terrain_sha']==t.version,'terrain')
            need(set(data)=={p.stem for p in (M/'final4h'/kind/s).glob('*.npz')},'stale file')
            for oid,q in data.items():
                reference=M/'product4'/kind/s/(oid+'.npz')
                need(sha(reference)==sha(M/'final4h'/kind/s/(oid+'.npz')),'candidate changed in transfer')
                seen[str(reference.relative_to(M))]=sha(reference)
            if idx.get('terrain_recheck'):
                # On a portable copy these absolute proof paths can be recovered by filename.
                receipt=M/'final4h/contact'/Path(idx['terrain_recheck']).name
                need(sha(receipt)==idx['terrain_recheck_sha'],'proof mismatch')
        proof=load(root/s/'ready.json');abs0=load(absolute/s/'ready.json')
        need(not proof['before']['intersections']and not proof['after']['intersections'],'coupled overlap')
        rows={r['id']:r for r in proof['rows']};hist={r['id']:r for r in abs0['rows']}
        decisions={x['id']:x for x in load(M/'final4h/lod22'/s/'decisions.json')['decisions']}
        need(set(rows)==set(hist)==set(decisions)=={k for k,q in before.items()if q['kind']=='building'},'inventory changed')
        totals[s]=dict(objects=len(before),buildings=len(rows),adopted=len(after),auxiliary=len(before)-len(rows),before_pairs=proof['before']['checked_pairs'],
                       after_pairs=proof['after']['checked_pairs'],counts=Counter(x['meta']['subtype']for x in before.values()))
        for k,q in before.items():
            qa=closure(q,t);need(qa['worst']<=.001,('ground',s,k))
            b=dict(site=s,id=k,kind=q['kind'],subtype=q['meta']['subtype'],seat_status=qa['status'],seat=qa['worst'],weld=bool(q['meta'].get('weld')),
                   base_sha256=seen[str(Path('product4/base')/s/(k+'.npz'))])
            for cast in (lambda x:x,f32):
                v=cast(q['v']);g=check(v,q['f']);need(g['ok']and not g['duplicate_positions'],'closed base')
            if k not in rows:
                ledger.append(b);continue
            r=rows[k];d=decisions[k];h=hist[k]
            need((k in after)==r['adopted']==d['replace']==h['adopted'],'retention')
            need(h['valid']==d['observations']['fixed_samples']['rays'],'full denominator')
            need(not h['added_vs_joint_neighbors_serious']and not h['added_vs_original_scene_serious'],'serious')
            x=after.get(k,q);components=[len(split(y['v'],y['f']))for y in (q,x)]
            need(components==[1,1],('components',s,k,components))
            p0=direct(q);p1=direct(x)if k in after else p0
            need(p1['roof']['groups']and p1['wall']['groups'],'surface roles')
            b.update(adopted=k in after,reasons=d['reasons'],method=d.get('method'),trial_count=len(d['trials']),generated=sum(i['generated']for i in d['trials']),
                     noise_m=d['observations']['noise_m'],source_roof_over=p0['roof']['n_bad'],source_wall_over=p0['wall']['n_bad'],
                     roof_over=p1['roof']['n_bad'],wall_over=p1['wall']['n_bad'],roof_groups=p1['roof']['groups'],wall_groups=p1['wall']['groups'],
                     max_roof_m=max(p1['roof']['max_m'],p1['roof']['max_f32_m']),max_wall_m=max(p1['wall']['max_m'],p1['wall']['max_f32_m']),
                     active_sha256=sha(M/'final4h'/('lod22'if k in after else 'base')/s/(k+'.npz')))
            if b['roof_over']or b['wall_over']:
                need(k not in after and p0==p1 and b['active_sha256']==b['base_sha256'],'changed nonplanar body')
                save(dst/'retained'/s/(k+'.json'),dict(site=s,id=k,original_sha256=b['base_sha256'],active_sha256=b['active_sha256'],
                     retained=True,stage1=p0,stage2=p1,source_method=q['meta'].get('method'),decision=d['reasons']))
            if k in after:
                need(r['n_valid']==h['valid']and r['n_old30']==h['old_near']and r['n_new30_final']==h['live_near'],'paired rays')
                need(r['severe_original']==r['severe_final']==0 and not b['roof_over']and not b['wall_over'],'adopted gate')
                score=next(tr for tr in d['trials']if tr['mode']==d['mode'])
                need(score['eligible']and score['better']and not score['reasons'],'gate reason')
                b['mode']=r['mode'];b['observed']=r['observed'];b['inferred']=r['inferred']
                for attr in ('overall','roof','wall','roof_with_cues','vertical_including_roof_units'):
                    n=r[attr+'_n'];b[attr+'_n']=n
                    if not n:continue
                    a=r[attr+'_old_mean_clipped_1m'];z=r[attr+'_new_mean_clipped_1m']
                    b.update({attr+'_old':a,attr+'_new':z,attr+'_delta':z-a})
                    if attr in ('wall','roof')and n>=12:need(z-a<=b['noise_m'],'worsening beyond policy')
                if b['overall_delta']>=0.:need('lower_3d_residual'not in d['reasons']and d['reasons'],'unsupported downgrade')
            for attr in ['valid','old_near','live_near','old_free','live_free','historical_serious','current_serious','added_vs_original_scene','added_vs_original_scene_serious']:
                b[attr]=h[attr]
            ledger.append(b)
        print(s,totals[s])
    records(dst/'bodies.csv',ledger)
    all_b=[r for r in ledger if r['kind']=='building'];passed=[r for r in all_b if r['adopted']];retain=[r for r in all_b if r['roof_over']or r['wall_over']]
    sig=lambda r:r['site']+'/'+r['id']
    need(len(ledger)==329 and len(all_b)==258 and len(passed)==219 and len(retain)==7,'expected product4 freeze totals')
    need(set(map(sig,retain))=={sig(r)for r in load(patches/'inventory.json')['objects']if r['nonplanar']},'diagnostic cohort not equal to measured violations')
    result=dict(sites=totals,n_products=len(ledger),n_buildings=len(all_b),n_auxiliary=len(ledger)-len(all_b),n_updated=len(passed),
       n_reused=len(all_b)-len(passed),count_contact_repaired=sum(r['weld']for r in ledger),n_attempts=sum(r['trial_count']for r in all_b),n_generated=sum(r['generated']for r in all_b),
       n_legacy_nonplanar=len([r for r in all_b if r['source_roof_over']or r['source_wall_over']]),retained_nonplanar=[dict(key=sig(r),roof_over=r['roof_over'],wall_over=r['wall_over'],peak_m=r['max_roof_m'])for r in retain],
       worst_new_roof_m=max(r['max_roof_m']for r in passed),worst_new_wall_m=max(r['max_wall_m']for r in passed),n_strictly_better=sum(r['overall_delta']<0 for r in passed),
       non_improved_mean=[dict(key=sig(r),delta_m=r['overall_delta'],noise_m=r['noise_m'],reasons=r['reasons'])for r in passed if r['overall_delta']>=0],
       adopted_lower_30cm_hits=[sig(r)for r in passed if r['live_near']<r['old_near']],observed_faces=sum(r['observed']for r in passed),inferred_faces=sum(r['inferred']for r in passed),
       absolute=load(absolute/'summary.json')['sites']['all']['totals'],scope='Fixed development domain. No held-out, integration, material or radiowave approval here.')
    for attr in ('overall','roof','wall','roof_with_cues','vertical_including_roof_units'):
        values=[r for r in passed if r.get(attr+'_n')];n=sum(r[attr+'_n']for r in values)
        result[attr]=dict(n_pooled=n,macro_old=np.mean([r[attr+'_old']for r in values]),macro_new=np.mean([r[attr+'_new']for r in values]),
           pooled_old=sum(r[attr+'_old']*r[attr+'_n']for r in values)/n,pooled_new=sum(r[attr+'_new']*r[attr+'_n']for r in values)/n,valid_bodies=len(values))
    save(dst/'report.json',result)
    save(dst/'sources.json',seen)
    print(len(ledger),len(all_b),len(passed),len(retain),result['overall'])
if __name__=='__main__':release_audit(*(M/v for v in sys.argv[1:]))
