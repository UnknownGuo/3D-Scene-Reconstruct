"""Read back welded indices, attribution, attachment, topology and publication digests."""
from arch import *

def partition(n,rows):
    faces=[k for t in rows for k in t['faces']]
    req(all(type(k) is int for k in faces) and sorted(faces)==list(range(n)),'not an exact disjoint partition')

def topology(v,f):
    req(v.ndim==f.ndim==2 and v.shape[1]==f.shape[1]==3 and len(f)>0 and np.isfinite(v).all(),'bad geometry')
    req(f.dtype.kind in 'iu' and f.min()>=0 and f.max()<len(v),'bad indices')
    req(len(np.unique(f))==len(v)==len(np.unique(v,axis=0)),'unused or duplicated vertices')
    req(len(np.unique(np.sort(f,axis=1),axis=0))==len(f),'duplicate triangle')
    area=stats_of_area(v,f);req(area.min()>1e-9,'zero area')
    edges=Counter((a,b) for i,j,k in f.tolist() for a,b in ((i,j),(j,k),(k,i)))
    req(max(edges.values())==1,'duplicated orientation or nonmanifold')
    bound=[(a,b) for a,b in edges if (b,a) not in edges]
    req(len(bound)>0 and Counter(a for a,b in bound)==Counter(b for a,b in bound) and len({a for a,b in bound})==len(bound),'open contact rims not cycles')
    return dict(open_edges=len(bound),area_m2=round(float(area.sum()),6))

def audit_site(site,out):
    root=out/site;patch=load(root/'patch.json');summary=load(root/'summary.json')
    m=load(BASE/'integrated'/site/'rt/manifest.json');bs=list(buildings(site));ids={b.id for b in bs}
    req(summary['patch_sha256']==sha(root/'patch.json'),'patch digest drift')
    req(set(patch)=={'site','assignments','extras'} and patch['site']==site,'schema')
    req({r['id'] for r in patch['assignments']}==ids,'building list mismatch')
    req({p.stem for p in (root/'buildings').glob('*.json')}==ids,'unexpected or missing receipts')
    allowed=set(m['material_names'])|{'glass'};cams=load(root/'modeling_cameras.json');named={c['camera']:c for c in cams.values()}
    req(len(named)==len(cams) and all(c['role']=='modeling' for c in named.values()),'role or camera duplication')
    faces=0;groups=0;local=0;regional=0;fragments=0;proxies=0;graded=set();typed=Counter();direct=0
    for b in bs:
        rows=[r for r in patch['assignments'] if r['id']==b.id];partition(len(b.f),rows);faces+=len(b.f)
        receipt=load(root/'buildings'/(b.id+'.json'));req(receipt['tri_sha256']==digest(b.f),'ledger order drift')
        assigned=np.empty(len(b.f),object)
        for a in rows:
            req(a['material'] in allowed and a['evidence']['tri_sha256']==digest(b.f),'assignment binding')
            req(abs(b.area[a['faces']].sum()-a['evidence']['area_m2'])<.0001,'assignment area')
            assigned[a['faces']]=a['material']
            if a['material']!=b.obj['material']:graded.add(b.id)
        for g,v in zip(b.groups,receipt['segments'],strict=True):
            req((g.role,g.key)==(v['role'],v['group']) and (assigned[g.faces]==v['applied']).all(),'group split')
            if g.role not in ('roof','arch','skylight','wall'):continue
            groups+=1
            for w in v['views']:
                req(cams[str(w['seq'])]['camera']==w['camera'],'camera mismatch')
            if v['material']:
                req(len({w['camera'] for w in v['views'] if w['shared']>0})>=2 and v['max_pair_deg']>=8,'single view material')
                if 'local_votes' in v:regional+=1
                else:direct+=1
                typed[g.role+'/'+v['material']]+=1
            else:proxies+=1
            if v.get('local_votes',v).get('shared_samples',0)>=8:local+=1
    seen={};geo=[];detailed=set();render={v['id']:v for v in load(root/'render_views.json')};measure=Counter()
    req(len(render)==len(patch['extras']),'render view count')
    for e in patch['extras']:
        ev=e['evidence'];name=e['id'];req(name not in seen and e['parent'] in ids and name in render and e['material'] in allowed,'fixture identity')
        req(ev['source']=='inferred' and ev['separation_deg']>=8 and len(set(ev['cameras']))>=2 and set(ev['cameras'])<=set(named),'fixture evidence')
        req(all(c['role']=='modeling' and cams[str(c['seq'])]['camera']==c['camera'] for c in ev['views']),'fixture camera provenance')
        file=root/e['mesh'];req(file.resolve().is_relative_to(root.resolve()) and ev['mesh_sha256']==sha(file),'fixture path or digest')
        with np.load(file,allow_pickle=False) as z:v=z['v'];f=z['f']
        result=topology(v,f);topology(v.astype('<f4'),f)
        b=next(b for b in bs if b.id==e['parent']);g=next(g for g in b.groups if g.key==ev['group'] and g.role in ('roof','wall'))
        if e['kind']=='railing':
            slab=seen[ev['support_id']];req(abs(v[:,2].min()-slab.v[:,2].max())<.0001,'floating railing')
            req(MultiPoint(slab.v[:,:2]).convex_hull.covers(MultiPoint(v[:,:2]).convex_hull),'overhanging rail')
        else:
            d=(v-b.tri[g.faces[0],0])@g.n
            req(abs(d.min())<.0005 and d.max()>.01 and (d[f].max(1)>.002).all(),'duplicate contact skin, penetration or floating')
        seen[name]=NS(v=v,f=f);geo.append(dict(id=name,kind=e['kind'],parent=e['parent'],vertices=len(v),triangles=len(f),**result))
        detailed.add(b.id);measure[e['kind']]+=1
    req({str(p.relative_to(root)) for p in (root/'mesh').glob('*.npz')}=={e['mesh'] for e in patch['extras']},'orphan geometry')
    return dict(site=site,buildings=len(bs),faces=faces,segments=groups,local_multi_view_segments=local,direct=direct,regional=regional,
       fallback_segments=proxies,typed=dict(typed),nondefault_shell=len(graded),with_extras=len(detailed),any_upgrade=len(graded|detailed),
       retained=len(ids-(graded|detailed)),fixtures=len(geo),fixture_counts=dict(measure),geometry=geo,patch_sha256=summary['patch_sha256'])

def rollup(root,names=sites):
    req(root.resolve().is_relative_to(ROOT),'workspace')
    index=load(root/'index.json');req([r['site'] for r in index]==list(names),'site order')
    stats=[audit_site(s,root) for s in names]
    req(all(t['patch_sha256']==s['patch_sha256'] for t,s in zip(index,stats,strict=True)),'site digest mismatch')
    totals={k:sum(t[k] for t in stats) for k in ('buildings','faces','segments','local_multi_view_segments','direct','regional','fallback_segments','nondefault_shell','with_extras','any_upgrade','retained','fixtures')}
    for k in ('modeling_cameras','sample_view_pairs','vlm_calls'):totals[k]=sum(t[k] for t in index)
    for rows,fields in [(stats,['typed','fixture_counts']),(index,['material_buildings','areas_m2'])]:
        for k in fields:totals[k]={m:round(x,5) for m,x in sum((Counter(t[k]) for t in rows),Counter()).items()}
    totals.update(extra_v=sum(g['vertices'] for r in stats for g in r['geometry']),extra_f=sum(g['triangles'] for r in stats for g in r['geometry']))
    req(totals['direct']+totals['regional']+totals['fallback_segments']==totals['segments'],'unit mismatch')
    if list(names)==list(sites):req(totals['buildings']==258 and len(index)==7,'fixed roster mismatch')
    with (root/'render_views.tsv').open('w',encoding='utf-8',newline='') as out:
        tab=csv.writer(out,delimiter='\t');tab.writerow(['site','parent','id','kind','camera','seq','role','original','u','v','depth_z','width','height','photo_sha256','camera_file'])
        for s in names:
            for item in load(root/s/'render_views.json'):
                hits=0
                for c in item['views']:
                    u,v=c['uv'];h,w=c['shape'];hits+=int(0<=u<w and 0<=v<h and c['range_z_m']>1)
                    tab.writerow([s,item['parent'],item['id'],item['kind'],c['camera'],c['seq'],c['role'],c['original'],u,v,c['range_z_m'],w,h,c['photo_sha256'],s+'/modeling_cameras.json'])
                req(hits>=2,'insufficient in-frame renderer views')
    cases=load(ROOT/'pi_review.json')
    with (root/'pi_review.tsv').open('w',encoding='utf-8',newline='') as out:
        tab=csv.writer(out,delimiter='\t');tab.writerow(['site','id','status','question','options','camera','crop','outline','crop_sha256','original','photo_sha256'])
        for r in cases:
            for v in r['views']:
                req(v['role']=='modeling' and sha(v['crop'])==v['crop_sha256'],'crop identity')
                tab.writerow([r['site'],r['id'],r['status'],r['question'],'|'.join(r['options']),v['camera'],v['crop'],v['outline'],v['crop_sha256'],v['original'],v['photo_sha256']])
    save(root/'verification.json',dict(totals=totals,sites=stats));return totals

if __name__=='__main__':
    print(json.dumps(rollup(ROOT/sys.argv[1]),ensure_ascii=False,indent=1))
