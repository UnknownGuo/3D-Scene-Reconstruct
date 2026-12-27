"""Three reversible inspection layers in independent Blender files, never a product selection."""
from topology_base import *
from policy import O,unionarea
def build(s):
    p=P2/'scenes'/s
    y=load(p/'layout.json');u=O/'scenes'/s;u.mkdir(parents=True,exist_ok=True)
    assert digest(Path(y['parent']))==y['digest']
    original=load(p/'native.json')
    assert digest(p/'development.blend')==original['model_sha256']
    with np.load(p/'native.npz') as a: changes={k:a[k] for k in a}
    rows={r['id']:r for r in load(O/'fit'/(s+'.json')) if r['mode']=='linked'}
    a1=control(s);selected=[];sensitivity={}
    for k,r in rows.items():
        assert r['status']=='evaluated'
        if k not in y['inspect'] or a1[k]['high_group']=='high':continue
        if set(r['blocks'])-{'R3_structure','R5_not_sole_proxy','regions'}:continue
        with np.load(O/'fit'/s/k/'linked/oof.npz')as a:
            S=a['U'];T=np.abs(a['reference']-S[:,2])>.30;N=np.abs(a['pred']-S[:,2])>.30
            before,after=unionarea(S,T),unionarea(S,N)
        g=r['before']['p90']-r['after']['p90']
        sensitivity[k]=dict(before=before,after=after,gain_m=g,new=int((N&~T).sum()),recovered=int((T&~N).sum()),unresolved=r['blocks'])
        if g>.001 and before['cells']>=after['cells'] and before['largest_xy_m2']>=after['largest_xy_m2']:selected.append(k)
    base11,_,base13,_=list(y['added_layers'].values())
    def layer(name,base,ids,slug):
        j=y['original_layers']+len(y['added_layers'])
        keep=[];new=[]
        for uid in base:
            if uid.split('.')[0] in ids:continue
            keep.append(uid)
            if uid in y['created']:y['created'][uid]['mask'].append(j)
        for k in sorted(ids):
            folder=(O/'fit'/s/k/'linked' if slug=='joint' else O/'movable_rim'/s/k/'D')
            for label,(v,f,t) in read_parts(folder).items():
                uid=k+'.'+slug+'.'+label;new.append(uid)
                if uid in y['created']:
                    y['created'][uid]['mask'].append(j);continue
                role='wall' if label=='wall' else 'column' if label.startswith('post') else 'roof'
                y['created'][uid]=dict(mask=[j],parent_id=k,role=role,component='service' if label.startswith('unit') else role,
                  evidence=str(folder.relative_to(W)),source='inferred',basis='Review only. No waiver. Includes unresolved local quality, support and historical failures.')
                for ext,arr in [('v',v),('f',f),('id',t)]:changes[uid+'_'+ext]=np.ascontiguousarray(arr,'f'if ext=='v'else'i')
        y['added_layers'][name]=keep+new
    layer('15 联解对照 · 局部仍有退化',base11,selected,'joint')
    layer('16 全量联解 · 含未通过项',[],rows,'joint')
    path=O/'movable_rim'/(s+'.json')
    D=[r['id']for r in load(path)if r['edited']and r['variant']=='D']if path.exists()else []
    if D:layer('17 改边界后调整檐高 · 仅诊断',base13,D,'rim')
    y.update(stage='upgrade-review',sensitivity=sensitivity,highlight=selected,interaction=D)
    y['note']+='\n15 与 11 互切，仅突出开发样本中部分指标改善的对象。16 独立展示全部联解候选。17 与 13 对照，在既有调整上移动檐高。均含失败项，禁作默认或电磁输入。\n'
    save(u/'layout.json',y);np.savez_compressed(u/'changes.npz',**changes)
    print(y['parent'])
def verify(s):
    u=O/'scenes'/s;spec=load(u/'layout.json');n=load(u/'native.json');p=P2/'scenes'/s
    assert digest(u/'development.blend')==n['model_sha256'] and n['radio_buffers_unchanged'] and n['restored']
    for l,ids in load(p/'native.json')['layers'].items():assert n['layers'][l]==ids
    with np.load(p/'native.npz')as a,np.load(u/'native.npz')as b,np.load(u/'changes.npz')as c:
        assert set(b)==set(c) and all(np.array_equal(b[k],c[k])for k in b)
        assert all(np.array_equal(a[k],b[k])for k in a)
    assert not(set(spec['highlight'])&{k for k,v in control(s).items() if v['high_group']=='high'})
    print(s,len(n['edits']),n['radio_objects'],spec['highlight'],spec['interaction'])
if __name__=='__main__':(build if sys.argv[1]=='build'else verify)(sys.argv[2])
