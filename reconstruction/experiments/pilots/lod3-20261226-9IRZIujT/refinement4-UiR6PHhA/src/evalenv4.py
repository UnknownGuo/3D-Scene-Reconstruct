"""Frozen external component diagnostic. Comparative projections use registered modeling-review depth only.
Never write a geometry decision, a primary score or a preceding supplementary outcome.
"""
from aggregate4 import *
from paired4 import bind,pad,agrees,effect
PARENT=D/'review/supplement'
DEST=D/'review/envelope'
MASKS=['expanded','whole','exterior','previous_expanded','previous_whole','original']
CONDITIONS=['lod22','v3','physical','hardware','detailed','envelope']
def copy5(r):
    t={k:r[k]for k in ('pixels','views')}
    if r['pixels']:
        for k in ('near_counts','sum_abs2','mae2','within30'):
            t[k]=list(r[k])+[r[k][-1]]
    return t
def observe(k,cam,held,fix,more,ref,extra,prev):
    meta=load(DATA/k/'source.json')
    f,_,groups=read_assembly(*held['physical'],k)
    h,_,hardware=read_assembly(*held['hardware'],k)
    r,g,actual=read_assembly(*held['detailed'],k)
    end,g2,allobjs=read_assembly(*held['envelope'],k);off=len(actual)
    need(end['geometry']==r['geometry']and allobjs[:off]==actual and [o['id']for o in allobjs[off:]]==[o['id']for o in extra],'exterior change')
    need(meta['role']=='modeling'and meta['binding']['modeling_only']and digest(DATA/k/'source.json')==r['inputs']['source.json'] and
         f['geometry']==h['geometry']==r['geometry'],'photogrammetry sources')
    stage=base(k);old=old_assembly(k);n=len(hardware)
    need(actual[:n]==hardware and len(hardware)==len(groups),'derivative lineage')
    need([o['id']for o in actual[n:]]==[o['id']for o in more]and [o['id']for o in hardware if 'fittings'in o]==[o['id']for o in fix],'new groups')
    a=make(stage,[]);b=make(stage,old)if old else a
    d=make(change(stage,f['deck']),[])if f['deck']else a
    p=make(g,groups)if groups or f['deck']else a
    # Preserve original triangle order. Mark only the appended fasteners on the hardware layer.
    split=[];isfit=[False]
    for u,v in zip(groups,hardware):
        t=len(u['parts']);need(u['id']==v['id']and u['parts']==v['parts'][:t],'base not a prefix')
        split.append(u);isfit.append(False)
        if t<len(v['parts']):split.append({'parts':v['parts'][t:]});isfit.append(True)
    isfit=np.array(isfit,bool)
    gear=make(g,split)if fix else p;last=make(g,actual)if more else gear
    exterior=make(g2,allobjs)
    rows=[r for r in meta['framebook']if r['role']=='review']
    need(len(rows)==ref['nviews']==len(ref['views']),'camera count')
    full=Sums(len(MASKS),6);units=Sums(len(extra),6);frames=[]
    for row,q in zip(rows,ref['views']):
        i=row['i'];t=cam.j['frames'][i]
        need(t['role']=='modeling'and q['name']==t['name']==row['name'] and views.get_role(t['name'])=='review'and q['crop']==row['crop'] and q['i']==i and q['depth']==cam.j['files'][t['depth']],'non-review input')
        C=camera_read(cam,row);z=C['z'];ok=hits(z);cache={}
        need(cam.receipts[row['name']]['depth']==q['depth'],'depth mismatch')
        def plot(obj):
            if id(obj)not in cache:cache[id(obj)]=render(C,obj)
            return cache[id(obj)]
        z0,_=plot(a);z3,i3=plot(b);zd,_=plot(d);zp,ip=plot(p);zh,ih=plot(gear);zx,ix=plot(last)
        ze,ie=plot(exterior)
        layers=[z0,z3,zp,zh,zx,ze]
        raw=ok&((i3>=0)|(ip>=0)|altered(z0,zd)|altered(z0,zp))
        whole=ok&(hits(z0)|hits(z3)|hits(zp))
        need(raw.sum()==q['pixels'][BINS.index('union')]and whole.sum()==q['pixels'][BINS.index('whole')],'old camera coverage')
        from_fitting=ok&isfit[ih+1]if fix else np.zeros_like(ok)
        new=ok&(ix>=n)if more else np.zeros_like(ok)
        near=raw|from_fitting|new
        all_pixels=whole|near
        need(not np.any(ok&~from_fitting&altered(zh,zp,1.e-5))and not np.any(ok&~new&altered(zx,zh,1.e-5)),'unattributed triangles')
        projected=ok&(ie>=off)
        need(not np.any(ok&~projected&altered(ze,zx,1.e-5)),'unlabelled exterior')
        counts=[]
        for j,m in enumerate([near|projected,all_pixels|projected,projected,near,all_pixels,raw]):
            count=int(m.sum());counts.append(count)
            if count:full.add(np.full(count,j,'i'),[err(dep[m],z[m])for dep in layers])
        if projected.any():units.add(ie[projected]-off,[err(dep[projected],z[projected])for dep in layers])
        frames.append(dict(i=i,counts=counts))
    results={n:full.measures(i)for i,n in enumerate(MASKS)}
    agrees(results['original'],pad(ref['metrics']['union']))
    for field in ('expanded','whole'):agrees(results['previous_'+field],prev['metrics'][field],range(5))
    per=[dict(id=o['id'],kind=o['kind'],metrics=units.measures(i))for i,o in enumerate(extra)]
    need(sum(t['metrics']['pixels']for t in per)==results['exterior']['pixels'],'per-item denominator')
    return dict(metrics=results,items=per,views=frames)
def run():
    held,releases,fix,more,oldset=bind()
    path,lock=held['envelope']=read_release('envelope')
    record=load(path/'verified.json')
    releases['envelope']=digest(path/'locked.json')
    need(releases['envelope']==record['lock'] and releases['detailed']==record['source']==lock['envelope_parent'] and record['primary_only'] and not record['formal'],'frozen identity')
    ledger=load(path/'envelope.json');need(digest(path/'envelope.json')==lock['envelope_data'],'ledger')
    extra=ledger['accepted'];keys=readlist()
    parent=load(PARENT/'summary.json')
    need(parent['roster']==digest(PARENT/'roster.json') and not parent['formal'] and parent['spec']['releases']=={k:v for k,v in releases.items()if k!='envelope'},'previous analysis')
    need(set(keys)==set(lock['keys'])and set(extra)==set(record['rows']),'denominator')
    where=DEST/'roster.json'
    spec=dict(methods=CONDITIONS,masks=MASKS,releases=releases,covered=sorted(extra),cohort=digest(R/'cohort.json'),
        code=digest(Path(__file__)),parent=digest(PARENT/'summary.json'),modeling_only=True,formal=False)
    if where.exists():need(load(where)==spec,'post-freeze comparison already registered with other settings')
    else:write(where,spec)
    token=digest(where);records={};seen=0
    for s in sorted({k.split('/')[0]for k in keys}):
        cam=None
        for k in keys:
            if not k.startswith(s+'/'):continue
            prior=PARENT/k/'paired.json';prev=load(prior)
            old=locations('physical',k)/'assessment.json';ref=load(old)
            need(prev['original']==digest(old)and prev['roster']==parent['roster']and prev['key']==ref['key']==k and ref['release']==releases['physical'],'reference identity')
            at=DEST/k/'paired.json'
            if at.exists():
                row=load(at);need(row['roster']==token and row['parent']==digest(prior) and row['key']==k,'existing receipt')
            else:
                if k in extra:
                    if cam is None:cam=host(s)
                    row=observe(k,cam,held,fix.get(k,[]),more.get(k,[]),ref,extra[k],prev)
                else:
                    need(lock['keys'][k]==held['detailed'][1]['keys'][k],'unexpected version change')
                    m=prev['metrics'];u,v=copy5(m['expanded']),copy5(m['whole'])
                    row=dict(metrics=dict(expanded=u,whole=v,exterior=dict(pixels=0,views=0),previous_expanded=u,
                            previous_whole=v,original=copy5(m['original'])),views=[],items=[])
                row.update(key=k,parent=digest(prior),roster=token,recalculated=k in extra,nviews=prev['nviews'])
                write(at,row)
            records[k]=row
            if k in extra:
                seen+=1;print(now(),k,seen,len(extra),row['metrics']['exterior']['pixels'],flush=True)
        registered.Cameras.image.cache_clear();registered.Cameras.depth.cache_clear()
    def report(ks):
        m={b:collapse(records[k]['metrics'][b]for k in ks)for b in MASKS}
        for b,v in m.items():
            v['change']=Counter(effect(records[k]['metrics'][b],4,5)for k in ks)
            v['v3_to_final']=Counter(effect(records[k]['metrics'][b],1,5)for k in ks)
        return dict(n=len(ks),metrics=m,views=sum(records[k]['nviews']for k in ks),coverage=sum(bool(lock['keys'][k]['active'])for k in ks),
          groups=sum(lock['keys'][k]['active']for k in ks),parts=sum(lock['keys'][k]['parts']for k in ks))
    sets=dict(all=list(keys),wide=[k for k,v in keys.items()if v['tag']!='v3'],pilot=[k for k,v in keys.items()if v['tag']=='v3'],changed=list(extra))
    sets.update({s:[k for k in keys if k.startswith(s+'/')]for s in sorted({k.split('/')[0]for k in keys})})
    scopes={s:report(ks)for s,ks in sets.items()}
    for scope in ['all','wide']:
        need(scopes[scope]['views']==parent['scopes'][scope]['views']and scopes[scope]['n']==parent['scopes'][scope]['n'],'cohort')
        for field in ('expanded','whole'):agrees(scopes[scope]['metrics']['previous_'+field],parent['scopes'][scope]['metrics'][field],range(5))
    units={k:{o['id']:dict(kind=o['kind'],score=o['metrics'],change=effect(o['metrics'],4,5))for o in records[k]['items']}for k in extra}
    kinds=Counter(o['kind']for g in units.values()for o in g.values())
    need(kinds==ledger['classes'],'missed groups')
    breakdown={}
    for cat in list(kinds)+['all']:
        rr=[v for g in units.values()for v in g.values()if cat=='all'or v['kind']==cat]
        pooled=collapse(u['score']for u in rr);pooled['scored_groups']=pooled.pop('buildings');pooled['group_views']=pooled.pop('views')
        breakdown[cat]=dict(groups=len(rr),trend=Counter(o['change']for o in rr),pooled=pooled)
    pooled=breakdown['all']['pooled'];out=scopes['all']['metrics']['exterior']
    need(pooled['pixels']==out['pixels']and np.allclose(pooled['sum_abs2'],out['sum_abs2']),'item totals')
    summary=dict(roster=token,spec=spec,rows=units,scopes=scopes,classes=breakdown,finished=now(),formal=False)
    write(DEST/'summary.json',summary)
    for s in ('all','wide'):
        for b in ('expanded','whole','exterior'):
            v=scopes[s]['metrics'][b];print(s,b,v['pixels'],v.get('mae2'),v['v3_to_final'],v['change'])
    for c,p in breakdown.items():print(c,p['groups'],p['trend'],p['pooled']['pixels'],p['pooled'].get('mae2'))
    print('VERIFIED MATCHED REVIEW',len(keys),len(extra),flush=True)
if __name__=='__main__':run()
