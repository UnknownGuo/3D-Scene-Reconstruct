"""Prepare and verify the phase two trial alongside *all* prior layers."""
from topology_base import *
def locked(root):
    summary=root/'assessment';record=load(summary/'locked.json')
    for name,h in record['files'].items():
        f=(root/name) if name.endswith('geometry.npz')else (summary/name)
        need(digest(f)==h,('changed after selection',name))
    need(digest(META/'policy.json')==record['policy'] and digest(W/'src/choose2.py')==record['source'],'selection code drift')
    return digest(summary/'locked.json')
def add_to_layout(site,root,ground,extra,assign,created,n,meta,clones):
    locked(root);state=load(root/'assessment'/site/'state.json')
    original={a:b for b,a in clones.items()};target=state['selected']
    kept=[];diagnostic=[];removed=defaultdict(list)
    for u in ground:
        spec=created.get(u)or meta[original.get(u,u)]
        if spec['parent_id']in target and spec.get('cls','building')=='building':
            removed[spec['parent_id']].append(u)
            continue
        kept.append(u)
        if u in created:created[u]['mask'].append(n)
    for k,r in target.items():
        need(len(removed[k])>=2,'no base to replace')
        kept.extend(assign(k,'topo',read_parts(root/r['artifact']),[n],r['artifact']))
    for r in state['diagnostics']:
        diagnostic.extend(assign(r['id'],'hyp',read_parts(root/r['artifact']),[n+1],r['artifact']))
    need(not set(kept)&set(diagnostic) and len(set(kept))==len(kept),'isolated overlay')
    extra['13 轮廓纠错 · 邻域复核']=kept
    extra['14 门廊与疑似漏建 · 待核']=diagnostic
    return ('13 由 11 独立派生，调整轮廓的对象　'+('、'.join(target)or'无')+
              '\\n14 只列待核建筑和门廊试算。各候选均含推断，不能作为真实新增栋数或电磁输入。\\n'
              '切回 11 可撤回本阶段全部调整。01 与 02 保留原版。\\n')
def check_layout(site,root,out,spec,a,db,scene):
    before=root/'inputs/scenes'/site
    original=load(before/'native.json');native=load(out/'native.json')
    need(all(native['layers'][l]==m for l,m in original['layers'].items()),'old layer mutation')
    state=load(root/'assessment'/site/'state.json')
    need(state['parent_model']==digest(before/'development.blend'),'changed stage one')
    with np.load(before/'native.npz')as src:
        need(all(k in a and np.array_equal(a[k],src[k])for k in src),'stage one vertices')
        nbase=len(src)
    checks=[];added=[]
    for tag,records in [('topo',list(state['selected'].items())),('hyp',[(q['id'],q)for q in state['diagnostics']])]:
        for k,v in records:
            items=read_parts(root/v['artifact']);new={}
            for name,q in items.items():
                u=k+'.'+tag+'.'+name
                got=tuple(a[u+'_'+z] for z in ['v','f','id'])
                need(all(np.array_equal(i,j)for i,j in zip(got,q)),'readback changed')
                new[name]=got;added.extend([u+'_'+z for z in ['v','f','id']])
            q=check_geometry(new);need(q['regular'] and q['closed'],'shape check')
            if tag=='topo':scene.put(k,tris_of(new))
            checks.append(dict(id=k,variant=tag,parts=list(items),qa=q))
    need(nbase+len(added)==len(a),'missing object')
    hits={k:scene.contacts(k,scene.bodies[k])for k in state['selected']}
    need(not any(hits.values()),'post-reopen collisions')
    views=list(native['layers'])
    extra=list(spec['added_layers'])
    need(extra[-1].startswith('14')and extra[-2].startswith('13'),'missing view')
    def membership(name):return set(native['layers'][name])
    old=membership(extra[0]);new=membership(extra[-2]);added_u=new-old;removed=old-new
    clones={v:k for k,v in spec['display_copies'].items()}
    def owner(u):return (spec['created'].get(u)or db[0][clones.get(u,u)])['parent_id']
    need({owner(u)for u in removed}==set(state['selected'])=={owner(u) for u in added_u},'unplanned replacement')
    need(new-added_u|removed==old and all('.topo.' in u for u in added_u),'membership rollback')
    need(not (new&membership(extra[-1])or membership(extra[-1])&set(spec['radio'])),'diagnostic leakage')
    save(out/'review13_check.json',dict(changed=checks,old_buffers=nbase,old_layers=len(views)-2,geometry_buffers=len(added),contacts=hits,restored=True,
          prior_members=sorted(removed),proposed_members=sorted(added_u),same_members=len(old&new),locked=locked(root)))
    print('VERIFIED_TOPOLOGY',site,len(checks),len(added),flush=True)
