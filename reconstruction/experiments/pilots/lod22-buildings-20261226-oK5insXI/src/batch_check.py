"""Audit saved objects, membership, scene contacts and RT import after reopening."""
from foundation import *
from audit import part,bundles,tris
from join_policy import Scene,face,tri,add_hits,self_count
from meshcraft import solid,edges,remove_lid,wall_loop,compact
from collections import Counter
def verify():
    c=load('scene.json');G=src(c['coarse']);p=load('plan.json');b=p['refinement'];j=load('job.json')
    old=bundles(G);db=bundles('.');m,d,l=db
    inv=load('inventory.json');gate=load('join.json');test=load('transfer.json');review=load('review.json')
    need(all(sha==digest(src(key))for key,sha in load('binding.json').items()),'frozen inputs changed')
    need(set(m)==set(old[0])|set(b['added']) and l[:7]==old[2],'scene membership')
    need(before_meta(p,old,db,b),'mesh metadata')
    signed=load('consumed.json')
    if signed:
        from registered import Cameras
        cams=Cameras()
        for name,row in signed.items():
            cam=j['frames'][cams.index[name]]
            need(cam['role']=='modeling' and row['depth']==j['files'][cam['depth']],'unauthorized depth')
            if 'image'in row:need(cams.hash[name]==row['image'],'unregistered RGB')
    check=load('blender_check.json');manifest=load('rt/manifest.json');rt=load('verified_rt.json')['rt']
    need(digest('model.blend')==check['sha256']==manifest['blend_sha256'],'wrong binary')
    need(rt['loaded_mesh_buffers_exact']and rt['checked_against_native']and not rt['solver_calls'],'RT import')
    need(set(manifest['objects'])==set(l[1]) and all(m[k]['variant']in ('core','common') and m[k]['source']in ('observed','inferred')for k in l[1]),'RT scope')
    need(all(m[k]['source']=='inferred' for k in b['added']+b['modified']),'unearned observations')
    oldqa=load(G/'native_qa.json');newqa=load('native_qa.json')
    need(oldqa['joints']==newqa['joints']and oldqa['wheels']==newqa['wheels'],'seam or vehicle grounding drift')
    local=load('local_edit.json');need(local['restored']and not local['em_candidates'],'edit isolation')
    need(set(local['edits'])=={u for u in b['modified']+b['added']if m[u]['role']=='roof'},'edit coverage')
    details={};approved={k for k,x in gate.items()if x['main']}
    need(approved==set(b['refit'])and {k for k,x in gate.items()if x['alt']}==set(b['options']),'decision drift')
    from adaptive import eligible
    additional=load('adaptive.json')
    need(set(additional)=={k for k,c0 in inv.items() if eligible(c0,test[k],review[k])},'missing retry')
    for k,q in additional.items():
        root=Path('objects')/k
        if 'proposed'in q:
            x=np.load(root/'samples.npz');z=np.load(root/'adaptive/oof.npz')
            need(np.array_equal(x['U'],z['U']) and np.array_equal(x['fold'],z['fold']),'adaptive denominator')
            need(stats(z['proposed']-z['U'][:,2])==q['proposed'],'changed candidate errors')
        if q.get('step_trial',{}).get('used'):
            previous=load(root/'continuous_guard/evaluation.json')
            need(previous['guard']=='insufficient local clearance'and not previous['allowed'],'initial rejection missing')
            need(q['allowed']and q['method']=='terrace'and not q['em'],'invalid split volume')
            need(q['seam']['shift_m']<.0006 and q['seam']['delta_m2']<.00005*inv[k]['area'],'changed footprint')
            for group in q['folds']:
                n=group['diagnostics']
                need(n['endpoints']==q['diagnostics']['endpoints'] and n['max_distance']<=1.6,'unsupported lower roof')
                need(n['n_train']+group['main']['n']==q['n'] and n['low']>=24 and n['gap_m']>1.85,'incorrect step split')
            for x in q['depth'].values():
                need(all(x['proposed'][f'within{h}']>=x['display'][f'within{h}'] for h in [30,50,80]),'worse step projection')
        if q['allowed']:
            need(all(f['main']['median']<=.125 and f['main']['p90']<=.30 for f in q['folds']),'invalid local rescue')
            need(q['diagnostics']['max_distance']<=1.6 and q['candidate_geometry']['closed'],'unsupported proposal')
            need(all(r['proposed']['pct30']>max(r['coarse']['pct30'],r['display']['pct30'])for r in q['depth'].values()),'unverified new envelope')
    for k,q in test.items():
        o=Path('objects')/k
        need(not q['issues']and not review[k]['issues'],'unresolved workflow error '+k)
        if inv[k]['category']!='building':
            need(k not in approved and not gate[k]['alt'],'converted suspect or open structure')
            continue
        if q['fit_complete']:
            A=np.load(o/'samples.npz');B=np.load(o/'oof.npz')
            need(np.array_equal(A['U'],B['U'])and np.array_equal(fold(A['U']),B['fold'])and np.all(np.isfinite(B['z'])),'OOF split')
            need(len(A['U'])==q['n']==sum(x['n_test']for x in q['folds']),'OOF denominator')
            need(all(x['score_surface']=='mesh'for x in q['folds']),'unstitched evaluation')
        if q['mesh_complete']:need(all(v['closed'] and v['open_edges']==0 and v['nonmanifold_edges']==0 for v in q['full_geometry'].values()),'invalid shell')
        if 'depth' in review[k]:
            for bucket in review[k]['depth'].values():
                need(len({r['n']for r in bucket.values()})<=1,'different view masks')
                for r in bucket.values():need(r['hits']+r['missing']==r['n'],'missing rays')
    for channel,body in [(0,'wall'),(1,'core')]:
        if not approved:continue
        orig=Scene(old,channel);now=Scene(db,channel)
        for k in sorted(approved):
            A=np.load(Path('objects')/k/'geometry.npz')
            for s in (body,'roof'):
                v,f=part(db,k+'.'+s);u,g=face(A,s)
                need(np.array_equal(v,u)and np.array_equal(f,g),'actual geometry changed '+k+'.'+s)
            prior=orig.contacts(k,orig.bodies[k]);hits=now.contacts(k,now.bodies[k])
            own=self_count(now.bodies[k]);need(not own and not add_hits(prior,hits),'new contact '+k)
            wa=part(db,k+'.'+body);roof=part(db,k+'.roof')
            q=solid(wa,roof)
            v,f=part(old,k+'.'+body);a,h=part(old,k+'.core')
            if not len(edges(f)):f=remove_lid(v,f,a[wall_loop(a,h)])
            u,g=wa
            need(np.array_equal(v[f][:,:,:2],u[g][:,:,:2]),'lower XY drift')
            fixed=~np.isin(f,wall_loop(v,f))
            need(np.array_equal(v[f][fixed],u[g][fixed]),'non-eave vertex movement on main admission')
            details.setdefault(k,{})[body]=dict(prior=prior,hits=hits,self=own,solid=q,unchanged_wall_corners=int(fixed.sum()))
        del orig,now
    if b['added']:
        need(set(l[8])==set(b['added']) and not set(l[8])&set.union(*(set(i)for i in l[:7])),'candidate leak')
        now=Scene(db,7)
        for k in b['options']:
            row=gate[k];t=now.bodies[k];o=Path('objects')/k
            if row['alt']=='modules':
                extra=np.vstack([tris(db,u)for u in l[8] if m[u]['parent_id']==k])
                base=np.vstack([tris(db,k+'.'+s)for s in ['wall','roof']])
                from audit import clip_pairs
                own=self_count(extra)+clip_pairs(extra,base);hits=now.contacts(k,extra)
            else:
                own=self_count(t);hits=now.contacts(k,t)
                folder=o/'partition' if row.get('repartitioned')else o
                if row['alt']=='adjacent':folder=folder/'adaptive'
                if row.get('precision_repair'):
                    folder=folder/'seam';note=load(folder/'evaluation.json')
                    need(row['alt']=='same_boundary' and note['max_hausdorff_m']<.0006 and note['n']==inv[k]['n'],'partition expansion')
                    need(note['status']=='verified' and not note['em'] and not note['hits'] and not note['self'],'unverified partition')
                opt=np.load(folder/('proposal.npz' if row['alt']=='boundary' else 'geometry.npz'))
                for s in ['wall','roof']:
                    need(np.array_equal(tris(db,k+'.outline.'+s),tri(face(opt,s))),'candidate differs from measurements')
                solid(part(db,k+'.outline.wall'),part(db,k+'.outline.roof'))
            need(not own and not hits,('conflicting isolated candidate',k,hits,own))
            details.setdefault(k,{})['alternative']=dict(hits=hits,self=own)
    summary=dict(site=c['site'],source=c['coarse'],total=len(inv),roles=Counter(u['category']for u in inv.values()),
       tested=sum(x['fit_complete']for x in test.values()),meshed=sum(x['mesh_complete']for x in test.values()),
       split_records=sum(x['registered']and x['kind']=='building' for x in test.values()),frames_used=len(signed),
       secondary=len(additional),main=b['refit'],candidates=b['options'],alternatives=Counter(gate[k]['alt']for k in b['options']),
       unchanged_objects=len(old[0])-len(b['modified']),conflicts=details,rt=rt,blender=check,source_immutable=True,
       independent_acceptance=False,local_changes=local['moved'],joints_unchanged=True,em_candidates=0,
       added_conflicts=0,prior=newqa['summary']['buildings'] if 'buildings'in newqa['summary']else {})
    save('verified.json',summary)
    print('VERIFIED',c['site'],len(inv),'main',len(b['refit']),'candidates',len(b['options']),'RT',rt['objects'],rt['triangles'],'added contacts 0',flush=True)
def before_meta(p,old,db,b):
    for k,d in old[0].items():
        if k in b['modified']:continue
        need(d==db[0][k],'unrelated metadata changed '+k)
        for name in ['v','f','mat',*d['attributes']]:
            key=k+'_'+name;need(np.array_equal(old[1][key],db[1][key]),'unrelated data changed '+key)
    return True
if __name__=='__main__':verify()
