"""Post-freeze paired diagnostics for the physical / fittings / detailed releases.
Reads the original modeling-only review pixels. No acceptance, training, fitting or rescoring
of the stored V4 run. Include every registered building in the comparison, even unchanged ones.
"""
from aggregate4 import *
CONDITIONS=['lod22','v3','physical','hardware','detailed']
MASKS=['expanded','whole','extra','fitting','original']
DEST=D/'review'/'supplement'
def effect(r,i=2,j=4):
    if not r['pixels']:return 'unscored'
    delta=r['mae2'][j]-r['mae2'][i]
    return 'improved'if delta< -1.e-8 else 'regressed'if delta>1.e-8 else 'same'
def pad(r):
    v={n:r[n]for n in ['pixels','views']}
    if r['pixels']:
        for n in ('near_counts','sum_abs2','mae2','within30'):
            v[n]=[r[n][i]for i in [0,1,3,3,3]]
    return v
def agrees(a,b,indices=[0,1,2]):
    need(a['pixels']==b['pixels']and a['views']==b['views'],'base sample mismatch')
    if b['pixels']:
        for i in indices:
            need(a['near_counts'][i]==b['near_counts'][i]and abs(a['sum_abs2'][i]-b['sum_abs2'][i])<1.e-5,'base values changed')
def bind():
    held={p:read_release(p)for p in CONDITIONS[2:]}
    releases={p:digest(f/'locked.json')for p,(f,_)in held.items()}
    for prev,label in [('physical','hardware'),('hardware','detailed')]:
        where,seal=held[label];stamp=load(where/'verified.json')
        need(releases[prev]==stamp['source'] and stamp['lock']==releases[label]and not stamp['formal'],'version guard')
    pf=held['hardware'][0]/'fittings.json';px=held['detailed'][0]/'additions.json'
    need(digest(pf)==held['hardware'][1]['fittings']and digest(px)==held['detailed'][1]['additions'],'auxiliary ledger')
    fits=load(pf)['rows'];extra=load(px)['accepted'];cover=set(fits)|set(extra)
    allkeys=set(readlist());need(cover<=allkeys,'invalid additions')
    for k in allkeys:
        a,b,c=(held[l][1]['keys'][k]for l in CONDITIONS[2:])
        need(a['geometry']==b['geometry']==c['geometry'],'host changed')
        need((k in fits or a==b)and(k in extra or b==c),'undisclosed change')
    return held,releases,fits,extra,cover
def observe(k,cam,held,fix,more,ref):
    meta=load(DATA/k/'source.json')
    f,_,groups=read_assembly(*held['physical'],k)
    h,_,hardware=read_assembly(*held['hardware'],k)
    r,g,actual=read_assembly(*held['detailed'],k)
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
    rows=[r for r in meta['framebook']if r['role']=='review']
    need(len(rows)==ref['nviews']==len(ref['views']),'camera count')
    full=Sums(len(MASKS),5);units=Sums(len(more),5);frames=[]
    for row,q in zip(rows,ref['views']):
        i=row['i'];t=cam.j['frames'][i]
        need(t['role']=='modeling'and q['name']==t['name']==row['name'] and views.get_role(t['name'])=='review'and q['crop']==row['crop'] and q['i']==i and q['depth']==cam.j['files'][t['depth']],'non-review input')
        C=camera_read(cam,row);z=C['z'];ok=hits(z);cache={}
        need(cam.receipts[row['name']]['depth']==q['depth'],'depth mismatch')
        def plot(obj):
            if id(obj)not in cache:cache[id(obj)]=render(C,obj)
            return cache[id(obj)]
        z0,_=plot(a);z3,i3=plot(b);zd,_=plot(d);zp,ip=plot(p);zh,ih=plot(gear);zx,ix=plot(last)
        layers=[z0,z3,zp,zh,zx]
        raw=ok&((i3>=0)|(ip>=0)|altered(z0,zd)|altered(z0,zp))
        whole=ok&(hits(z0)|hits(z3)|hits(zp))
        need(raw.sum()==q['pixels'][BINS.index('union')]and whole.sum()==q['pixels'][BINS.index('whole')],'old camera coverage')
        from_fitting=ok&isfit[ih+1]if fix else np.zeros_like(ok)
        new=ok&(ix>=n)if more else np.zeros_like(ok)
        near=raw|from_fitting|new
        all_pixels=whole|near
        need(not np.any(ok&~from_fitting&altered(zh,zp,1.e-5))and not np.any(ok&~new&altered(zx,zh,1.e-5)),'unattributed triangles')
        counts=[]
        for j,m in enumerate([near,all_pixels,new,from_fitting,raw]):
            count=int(m.sum());counts.append(count)
            if count:full.add(np.full(count,j,'i'),[err(dep[m],z[m])for dep in layers])
        if new.any():units.add(ix[new]-n,[err(dep[new],z[new])for dep in layers])
        frames.append(dict(i=i,counts=counts))
    results={n:full.measures(i)for i,n in enumerate(MASKS)}
    agrees(results['original'],pad(ref['metrics']['union']))
    per=[dict(id=o['id'],kind=o['kind'],metrics=units.measures(i))for i,o in enumerate(more)]
    need(sum(t['metrics']['pixels']for t in per)==results['extra']['pixels'],'per-item denominator')
    return dict(metrics=results,items=per,views=frames)
def run():
    held,releases,fix,extra,cover=bind()
    keys=readlist();dest=DEST/'roster.json'
    spec=dict(methods=CONDITIONS,masks=MASKS,releases=releases,covered=sorted(cover),cohort=digest(R/'cohort.json'),
              code=digest(Path(__file__)),scores=digest(D/'review/physical/summary.json'),modeling_only=True,formal=False)
    if dest.is_file():need(load(dest)==spec,'post-freeze experiment changed')
    else:write(dest,spec)
    token=digest(dest);records={};total=0
    for s in sorted({k.split('/')[0]for k in keys}):
        cam=None
        for k in keys:
            if not k.startswith(s+'/'):continue
            orig=locations('physical',k)/'assessment.json';ref=load(orig)
            need(ref['release']==releases['physical']and ref['key']==k and not ref['formal'],'original comparison')
            at=DEST/k/'paired.json';eid=digest(orig)
            if at.exists():
                r=load(at)
                need(r['original']==eid and r['roster']==token and r['key']==k,'stale peer')
            else:
                if k in cover:
                    if cam is None:cam=host(s)
                    r=observe(k,cam,held,fix.get(k,[]),extra.get(k,[]),ref)
                else:
                    u=pad(ref['metrics']['union']);v=pad(ref['metrics']['whole']);empty=dict(pixels=0,views=0)
                    r=dict(metrics=dict(whole=v,expanded=u,extra=empty,fitting=empty,original=u),items=[],views=[])
                r.update(key=k,original=eid,roster=token,nviews=ref['nviews'],recalculated=k in cover)
                write(at,r)
            if k in cover:
                total+=1
                print(now(),k,total,'of',len(cover),'roof/fittings pixels',r['metrics']['extra']['pixels'],r['metrics']['fitting']['pixels'],flush=True)
            records[k]=r
        registered.Cameras.image.cache_clear();registered.Cameras.depth.cache_clear()
    def report(selected):
        m={b:collapse(records[k]['metrics'][b]for k in selected)for b in MASKS}
        for b,v in m.items():
            v['change']=Counter(effect(records[k]['metrics'][b])for k in selected)
            v['v3_to_extended']=Counter(effect(records[k]['metrics'][b],1,4)for k in selected)
        return dict(n=len(selected),metrics=m,views=sum(records[k]['nviews']for k in selected))
    subsets={'all':list(keys),'wide':[k for k,v in keys.items()if v['tag']!='v3'],'extra':list(extra),'hardware':list(fix),'changed':sorted(cover)}
    results={s:report(ks)for s,ks in subsets.items()}
    orig=load(D/'review/physical/summary.json')['summary']
    need(results['all']['views']==orig['review']and results['wide']['n']==171,'denominators')
    before=results['all']['metrics']['original'];agrees(before,pad(orig['metrics']['union']))
    items={k:{o['id']:dict(kind=o['kind'],score=o['metrics'],change=effect(o['metrics'],3,4))for o in records[k]['items']}for k in extra}
    def characterize(xs):
        xs=list(xs);pooled=collapse(t['score']for t in xs)
        pooled['scored_groups']=pooled.pop('buildings')
        pooled['group_views']=pooled.pop('views')
        return dict(groups=len(xs),trend=Counter(o['change']for o in xs),pooled=pooled)
    classes=Counter(o['kind'] for v in items.values()for o in v.values());kinds={}
    for category in list(classes)+['all']:
        kinds[category]=characterize(o for v in items.values()for o in v.values()if category=='all'or o['kind']==category)
    need(classes==load(held['detailed'][0]/'verified.json')['classes'],'group types')
    stats=results['all']['metrics']['extra']
    need(kinds['all']['pooled']['pixels']==stats['pixels']and np.allclose(kinds['all']['pooled']['sum_abs2'],stats['sum_abs2']),'projection totals')
    final=dict(roster=token,spec=spec,rows=items,scopes=results,classes=kinds,finished=now(),formal=False)
    write(DEST/'summary.json',final)
    for key in MASKS:
        v=results['all']['metrics'][key]
        print(key,v['pixels'],v.get('mae2','-'),v['change'])
    for category,summary in kinds.items():
        m=summary['pooled'];print(category,summary['groups'],summary['trend'],m['pixels'],m.get('mae2','-'))
    print('POST-FREEZE COMPLETE',len(records),len(cover),len(extra),flush=True)
if __name__=='__main__':run()
