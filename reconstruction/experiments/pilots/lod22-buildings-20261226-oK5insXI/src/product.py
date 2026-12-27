"""Build only the subject components while retaining the original object matrices and all other arrays."""
from foundation import *
from meshcraft import *
from collections import Counter
def pack(case,R,engine=assemble):
    roof,opt,walls,qa=engine(R,case)
    G=src(case['coarse']);plan=load(G/'plan.json');db=plan['objects'];A=dict(np.load(G/'plan.npz'))
    k=case['target'];plan['focus']=k
    plan['details']='LoD2–LoD2.2 建筑开发验证'
    palette={'vault':'d6e3e7','runoff':'81969d','curb':'aab5be','light_cap':'f3f5ec','light_face':'42768a','option':'f3aa47','flat_slab':'9eacae'}
    plan['palette'].update(palette)
    slots=list(plan['palette'].keys())
    rows=load('frames.json')['frames'];inputs=[q['index'] for q in rows if q['role']=='primary']
    def install(name,V,F,colors,attrs,detail):
        ob=db[name];g=ob['group']
        need(sum(x['group']==g for x in db.values())==1,'shared immutable mesh')
        meta=plan['meshes'].get(g,{})
        for old in meta.get('attributes',[]):A.pop(g+'_'+old,None)
        m=np.array(ob['M'])
        vv=world(V,np.linalg.inv(m)).astype('f')
        need(np.array_equal(world(vv,m).astype('f'),V),'precision loss in transform')
        A[g+'_v']=vv;A[g+'_f']=np.asarray(F,dtype='i');A[g+'_mat']=np.asarray(colors,'i')
        for key,y in attrs.items():
            need(len(y)==len(F),'attribute length')
            A[g+'_'+key]=np.array(y,'i')
        plan['meshes'][g]=dict(attributes=list(attrs),vertices=len(V),triangles=len(F))
        ob.update(source='inferred',status='development')
        ob['detail'].update(profile=R['kind'],trace='fit.json / evidence.json',**detail)
    for suffix,(v,f) in walls.items():
        core=suffix=='.core'
        flag=v[f,2].max(1)<case['base']+.00002 if core else v[f,2].min(1)<case['base']-.00002
        attrs={'base_cap' if core else 'touches_skirt':flag}
        install(k+suffix,v,f,np.full(len(f),slots.index('wall')),attrs,dict(preserve_footprint=True))
    v,f,tag=roof
    t=v[f].astype(float);n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]
    col=np.full(len(f),slots.index('vault'))
    col[tag>=900]=slots.index('curb')
    col[(tag>=100)&(tag<500)]=slots.index('light_cap')
    col[(tag>=100)&(tag<500)&(abs(n[:,2])<.2)]=slots.index('light_face')
    if R['kind']=='parallel':
        col[np.isin(tag,[10,10+len(R['troughs'])])]=slots.index('flat_slab')
        # Identify complete strips by their longitudinal row, so an inclined roof has no diagonal colour artefacts.
        yy=bays.local(R['T'],t.reshape(-1,3))[:,1].reshape(-1,3)
        strip=(yy.max(1)+yy.min(1))/2
        trough=np.min(abs(strip[:,None]-np.array(R['troughs'])[None,:]),axis=1)
        col[(tag<100)&(trough<.21*R['period'])]=slots.index('runoff')
    if R['kind']!='parallel':col[tag==900]=slots.index('wall')
    install(k+'.roof',v,f,col,{'segment':tag},dict(frame_usage='development support; original MVS provenance in binding.json',
        editable_segments=np.unique(tag).tolist(),coverage='see evidence.json',method='model fit, not direct survey'))
    db[k+'.roof']['frame_index']=inputs
    if opt is not None:
        plan['layers'].extend(['08 主体与屋面推断','09 单看屋面推断'])
        for d in db.values():
            if 1 in d['layers']:d['layers'].append(8)
        u,g,ids=opt
        for num,code in enumerate(np.unique(ids)):
            vv,ff=compact(u,g[ids==code]);name=k+'.hypothesis.%02d'%(num+1)
            db[name]=dict(uid=name,parent_id=k,cls='building',role='roof',source='inferred',status='development',variant='candidate',group=name,M=db[k+'.roof']['M'],layers=[8,9],frame_index=inputs,detail={})
            install(name,vv,ff,np.full(len(ff),slots.index('option')),{'segment':np.full(len(ff),code)},
                dict(candidate_only=True,reason='partial support at repeated adjacent roof modules',evidence=R['optional'][num],em=False))
    if Path('proposal.json').is_file():
        need(opt is None,'overlay and substitution must be disjoint')
        S=load('proposal.json')
        B=np.load('proposal.npz')
        plan['layers'].extend(['08 原场景与边界候选','09 只看候选单体'])
        for d in db.values():
            if 1 in d['layers'] and d['parent_id']!=k:d['layers'].append(8)
        for kind in ['wall','roof']:
            name=k+'.outline.'+kind
            db[name]=dict(uid=name,parent_id=k,cls='building',role=kind,source='inferred',status='development',variant='candidate',group=name,M=db[k+'.roof']['M'],layers=[8,9],frame_index=inputs,detail={})
            tag=B[kind+'_tag']
            ids=np.full(len(tag),slots.index('wall' if kind=='wall' else 'option'))
            if kind=='roof':
                ids[tag==900]=slots.index('wall')
                ids[(tag>=100)&(tag<500)]=slots.index('light_cap')
                ids[tag==904]=slots.index('curb')
            install(name,B[kind+'_v'],B[kind+'_f'],ids,{'segment':tag},dict(candidate_only=True,reason=S['infer_basis'],uncertain_wall_m=S['unsupported_wall_m'],
                evidence='proposal.json',em=False,ground_missing_m2=S['foundation']['missing_m2']))
        R['boundary_alternative']=True
        plan['numbers']['boundary_candidate']=k
    plan['numbers'].update(objects=len(db),source=dict(Counter(d['source']for d in db.values())),
        levels={str(i+1):sum(i+1 in d['layers'] for d in db.values())for i in range(len(plan['layers']))},
        roof_hypotheses=len(R.get('optional',[])))
    plan['layers'][0]='01 建筑精修 · 主模型'
    save('fit.json',R);save('shell_qa.json',qa);save('plan.json',plan)
    np.savez_compressed('plan.npz',**A)
    print(k,'roof triangles',len(f),'hypotheses',len(R.get('optional',[])),'shell',[(a,q['open_edges'],q['nonmanifold_edges'])for a,q in qa.items()])
if __name__=='__main__':
    c,j,A=runtime();pack(c,load('shape.json' if Path('shape.json').exists() else 'bays.json'))
