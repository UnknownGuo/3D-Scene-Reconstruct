"""Merge only authorized geometry into a private scene. Alternative units are display only."""
from foundation import *
from join_policy import face,layers,compact
from collections import Counter
from rhythm import local
def merge():
    c=load('scene.json');G=src(c['coarse']);plan=load(G/'plan.json');A=dict(np.load(G/'plan.npz'));db=plan['objects']
    inv=load('inventory.json');gate=load('join.json');meta=load('transfer.json')
    main=layers(gate,'main');alts=layers(gate,'alt');need(set(inv)==set(gate),'inventory')
    subs=[k for k in alts if gate[k]['alt']!='modules'];add=[];modified=[]
    if main or alts:
        plan['palette'].update(vault='bdd7dc',runoff='748e96',curb='9fadac',light_cap='eef3ee',light_face='42768a',option='e9a045',flat_slab='9eacae')
    slots=list(plan['palette'])
    if alts:
        plan['layers']+=['08 场景与候选建筑','09 仅看本轮候选']
        for u,d in db.items():
            if 1 in d['layers'] and not (d['parent_id']in subs and d['role']in ['wall','roof']):d['layers'].append(8)
    for k in sorted(set(main+alts)):
        folder=Path('objects')/k
        adaptive=gate[k]['alt']=='adjacent'
        R=load(folder/'adaptive/full.json')['shape'] if adaptive else load(folder/'fit.json')
        inputs=[f['index']for f in load(folder/'views.json')['frames']if f['role']=='primary']
        a=np.load(folder/'geometry.npz')
        def install(u,role,v,f,idx,attrs,extra,alt=False):
            if alt:
                need(u not in db and u not in plan['meshes'],'duplicate overlay')
                db[u]=dict(uid=u,parent_id=k,cls='building',role=role,variant='candidate',group=u,M=db[k+'.roof']['M'],layers=[8,9],detail={})
                add.append(u)
            else:modified.append(u)
            r=db[u];g=r['group'];m=np.array(r['M'])
            need(sum(d['group']==g for d in db.values())==1,'shared mesh')
            old=plan['meshes'].get(g,{})
            for name in old.get('attributes',[]):A.pop(g+'_'+name,None)
            relative=world(v,np.linalg.inv(m)).astype('f')
            need(np.array_equal(world(relative,m).astype('f'),v),'world coordinates not exact')
            A[g+'_v']=relative;A[g+'_f']=f.astype('i');A[g+'_mat']=np.broadcast_to(idx,len(f)).astype('i')
            for nm,val in attrs.items():
                need(len(f)==len(val),'missing face attribute');A[g+'_'+nm]=np.array(val,'i')
            plan['meshes'][g]=dict(vertices=len(v),triangles=len(f),attributes=list(attrs))
            r.update(status='development',source='inferred')
            if alt or role=='roof':r['frame_index']=inputs
            r['detail'].update(profile=R['kind'],candidate_only=alt,fit=str(folder/('adaptive/full.json' if adaptive else 'fit.json')),test=str(folder/('adjacent.json' if adaptive else 'fit_report.json')),
                scope='private development, not measured truth',**extra)
        def paint(v,f,tag,alt=False):
            t=v[f].astype(float);n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
            nz=abs(n[:,2])/np.maximum(np.linalg.norm(n,axis=1),1.e-16)
            color=np.full(len(f),slots.index('option'if alt else 'vault'))
            color[tag>=900]=slots.index('curb')
            light=(tag>=100)&(tag<500);color[light]=slots.index('light_cap')
            color[light&(nz<.2)]=slots.index('light_face')
            if R['kind']=='parallel':
                stripe=local(R['T'],t.reshape(-1,3))[:,1].reshape(-1,3)
                distance=abs((stripe.max(1)+stripe.min(1))[:,None]/2-np.array(R['troughs'])[None]).min(1)
                color[(tag<100)&(distance<.21*R['period'])]=slots.index('runoff')
                if not alt:color[np.isin(tag,[10,10+len(R['troughs'])])]=slots.index('flat_slab')
            color[tag==900]=slots.index('wall')
            return color
        if k in main:
            for s in ('wall','core'):
                v,f=face(a,s);below=inv[k]['base']
                attr={'base_cap':v[f,2].max(1)<below+.00002} if s=='core' else {'touches_skirt':v[f,2].min(1)<below-.00002}
                install(k+'.'+s,'wall',v,f,slots.index('wall'),attr,dict(original_plan=True,foot='frozen'))
            v,f=face(a,'roof');tag=a['roof_id']
            install(k+'.roof','roof',v,f,paint(v,f,tag),{'segment':tag},dict(editable_segments=np.unique(tag).tolist(),evidence=str(folder/'views.json')))
        if k not in alts:continue
        typ=gate[k]['alt']
        if typ=='modules':
            tag=a['extra_id']
            for j,code in enumerate(np.unique(tag)):
                v,f=compact(a['extra_v'],a['extra_f'][tag==code])
                install(k+'.hypothesis.%02d'%(j+1),'roof',v,f,slots.index('option'),{'segment':np.full(len(f),code)},
                   dict(reason='locally repeated adjacent bays only',evidence=R['optional'][j],em=False),True)
        else:
            if typ=='boundary':
                source=folder/'partition' if gate[k].get('repartitioned') else folder
                opt=np.load(source/'proposal.npz');info=load(source/'proposal.json')
                more=dict(reason=info['infer_basis'],uncertain_wall_m=info['unsupported_wall_m'],ground_missing_m2=info['foundation']['missing_m2'],evidence=str(source/'proposal.json'))
            elif typ=='adjacent':
                q=load(folder/'adjacent.json');opt=np.load(folder/'adaptive/geometry.npz')
                more=dict(reason='local roof patches supported by adjacent elevations, separated from the main scene',evidence=str(folder/'adjacent.json'),
                    support_files=str(folder/'adaptive/full.npz'),uncertain_cells=q['diagnostics']['distant'],foundation=q['foundation'])
            else:
                if gate[k].get('precision_repair'):
                    opt=np.load(folder/'seam/geometry.npz');note=load(folder/'seam/evaluation.json')
                    more=dict(reason=note['reason'],evidence=str(folder/'seam/evaluation.json'),max_shift=note['max_hausdorff_m'],foundation=note['foundation'])
                else:
                    opt=a;more=dict(reason='same footprint, neighbouring roof samples support shape, retained screen limitations',evidence=str(folder/'review.json'))
            for s in ('wall','roof'):
                v,f=face(opt,s)
                tag=opt[s+'_tag'] if typ=='boundary' else (opt['roof_id']if s=='roof'else np.full(len(f),900))
                mat=paint(v,f,tag,True)if s=='roof' else slots.index('wall')
                install(k+'.outline.'+s,s,v,f,mat,{'segment':tag},dict(**more,em=False,alternative=typ),True)
    plan['numbers'].update(objects=len(db),source=dict(Counter(d['source']for d in db.values())),
        levels={str(i+1):sum(i+1 in d['layers'] for d in db.values())for i in range(len(plan['layers']))})
    plan['layers'][0]='01 主场景 · 建筑验证'
    plan['refinement']=dict(refit=main,options=alts,substitutions=subs,added=add,modified=modified,ledger='join.json',release=False)
    save('plan.json',plan);np.savez_compressed('plan.npz',**A)
    save('case.json',c)
    print('MERGE',c['site'],len(db),'changed',len(modified),'added',len(add),flush=True)
if __name__=='__main__':merge()
