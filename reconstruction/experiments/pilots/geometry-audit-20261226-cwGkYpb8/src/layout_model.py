"""Development geometry layer plan and native data contracts, offline only."""
from foundation import *
from audit import bundles,part,clip_pairs
from join_policy import Scene,self_count,tri,add_hits
from meshcraft import solid
from cohort import units,W
import surface_review
def display_names(db):
    m,a,l=db
    return {k:k[:-5]+'.d1.roof' for k in sorted(set(l[0])&set(l[1]))if m[k]['cls']=='building'and m[k]['role']=='roof'}
def build(site,out,review,stage2=None):
    base=ROOT/'batch'/site;db=bundles(base);meta,arr,view=db
    out.mkdir(exist_ok=True,parents=True)
    has=(base/'review.blend').exists()
    model=base/('review.blend'if has else 'model.blend')
    if has:need(digest(model)==load(base/'review_view.json')['sha256'],'old scene changed')
    else:need(digest(model)==load(base/'blender_check.json')['sha256'],'old scene changed')
    n=len(view)+int(has);clones=display_names(db)
    rows=[r for r in load(review/'rows.json')if r['site']==site]
    need(len(clones)==len(rows),'missed common roofs')
    need(all(z['development01']=='prior_01' and z['radio02']=='prior_02'for z in rows),'release decision requires separate application')
    preview={r['id']:r for r in rows if r['inspect11']}
    diagnostic={r['id']:r for r in rows if r['diagnostic12']or r['inspect11']}
    ground=[clones.get(u,u)for u in view[0]if not (meta[u]['parent_id'] in preview and meta[u]['cls']=='building')]
    created={};changes={}
    def assign(k,tag,items,mask,record):
        result=[]
        for part,(v,f,t)in items.items():
            uid=k+'.'+tag+'.'+part
            role='wall' if part=='wall' else 'column' if part.startswith('post')else 'roof'
            component='service' if part.startswith('unit')else role
            need(uid not in created and uid not in meta,'duplicate object')
            created[uid]=dict(mask=list(mask),role=role,parent_id=k,component=component,source='inferred',
                    evidence=record,basis='development geometric hypothesis, no radio or acceptance; see adjacent evidence and uncertainty ledger')
            for name,val,dtype in [('v',v,'f'),('f',f,'i'),('id',t,'i')]:
                changes[uid+'_'+name]=np.ascontiguousarray(val,dtype=dtype)
            result.append(uid)
        return result
    extra={};tested=[]
    for k,r in diagnostic.items():
        items=units(W/r['evidence']);mask=[n,n+1]if k in preview else [n+1]
        names=assign(k,'test',items,mask,r['evidence'])
        if k in preview:ground.extend(names)
        tested+=names
    extra['11 固定轮廓 · 规整屋面复核']=ground
    extra['12 实验构件 · 含未通过项']=tested
    note=('内部开发检查点。建模与复核机位均属开发数据。\\n'
          '01 的建筑屋面已有独立网格，编辑不会影响原 02。02 的成员、几何及电磁包保持原状。\\n'
          '原有 08 至 10 视图在有候选的场景中保留。\\n'
          '11 在原 01 上仅试用固定轮廓下的规整候选。候选通过整栋三折、机位和装配检查，仍可能有局部结构错误。\\n'
          '12 仅展示实验构件，包含未过关方案。橙色凸块为推断，名称不代表真实设备类别。\\n'
          '11 试用编号　'+('、'.join(preview)or'无')+'\\n')
    if stage2 is not None:
        from assembly2 import add_to_layout
        note+=add_to_layout(site,stage2,ground,extra,assign,created,n+2,meta,clones)
    spec=dict(stage=1 if stage2 is None else 2,site=site,parent=str(model),digest=digest(model),
          original_layers=n,display_copies=clones,radio=view[1],created=created,added_layers=extra,
          inspect=list(preview),diagnostic=list(diagnostic),note=note)
    save(out/'layout.json',spec)
    np.savez_compressed(out/'changes.npz',**changes)
    print(site,'independent roofs',len(clones),'mixed',len(preview),'test',len(tested),flush=True)
def check(site,out,review,stage2=None):
    spec=load(out/'layout.json');native=load(out/'native.json');a=dict(np.load(out/'native.npz'));b=dict(np.load(out/'changes.npz'))
    need(native['model_sha256']==digest(out/'development.blend') and digest(spec['parent'])==spec['digest'],'file changed')
    need(set(a)==set(b)and all(np.array_equal(a[k],b[k])for k in a),'native geometry drift')
    db=bundles(ROOT/'batch'/site);scene=Scene(db,0)
    result={}
    for k in spec['diagnostic']:
        items={}
        for x in spec['created']:
            if x.startswith(k+'.test.'):
                items[x.split('.')[-1]]=tuple(a[x+'_'+z]for z in ['v','f','id'])
        verification={l:surface_review.evaluate(*q)for l,q in items.items() if l!='wall'}
        need(all(q['passed']for q in verification.values()),'native irregular geometry')
        solid_check=solid(items['wall'],items['roof'])
        t=np.vstack([tri(q)for q in items.values()])
        need(not self_count(t),'reopened self contact')
        if k in spec['inspect']:scene.put(k,t)
        result[k]=dict(surfaces=verification,solid=solid_check,used=k in spec['inspect'])
    for k in spec['inspect']:
        q=scene.contacts(k,scene.bodies[k]);need(not q,(k,q))
        result[k]['added_contacts']=q
    if stage2 is not None:
        from assembly2 import check_layout
        check_layout(site,stage2,out,spec,a,db,scene)
    save(out/'verification.json',dict(models=result,checked=len(result),identical_native_buffers=len(a),radio_unchanged=True,scope='independent editable data, numeric replay on exact model buffers'))
    print('NATIVE_OK',site,len(a),len(result),flush=True)
if __name__=='__main__':
    op,site,dest,review,*rest=sys.argv[1:]
    (build if op=='prepare'else check)(site,Path(dest),Path(review),Path(rest[0])if rest else None)
