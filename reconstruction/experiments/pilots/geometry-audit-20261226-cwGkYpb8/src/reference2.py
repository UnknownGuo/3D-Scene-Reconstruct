"""Blinded inventory comparison. No reference object goes into model generation.
The public polygons are an out-of-date/algorithmic planimetric proxy only."""
from topology_base import *
from ownership import pair
from assembly2 import locked
import zipfile,time
from shapely import affinity
def read_mn(out,clip,params,off):
    path=P2/'reference';receipt=load(path/'zip.json');z=path/'Minnesota.geojson.zip'
    need(digest(z)==receipt['digest'],'external integrity')
    y0,x0=params['latlon'];kx,ky=params['xy_per_degree'];dx,dy=off[:2]
    corner=np.array(clip.bounds).reshape(2,2)
    (x1,y1),(x2,y2)=(corner+[dx,dy])/[kx,ky]+[x0,y0]
    result={};raw={};n=0;types=Counter();parse=0;invalid=[];window=0
    with zipfile.ZipFile(z)as a, a.open('Minnesota.geojson')as f:
        for i,line in enumerate(f,1):
            line=line.strip().rstrip(b',')
            if not line.startswith(b'{"type":"Feature"'):
                need(line in (b'{',b'}',b'[',b']',b'"type":"FeatureCollection"',b'"features":',b''),('unexpected record',i));continue
            row=json.loads(line);n+=1;g=row['geometry'];kind=g['type'];types[kind]+=1
            if kind=='Polygon':
                outer=g['coordinates'][0];xx,yy=zip(*outer)
                if max(xx)<x1 or min(xx)>x2 or max(yy)<y1 or min(yy)>y2:continue
            window+=1
            a0=sh.from_geojson(json.dumps(g));p=affinity.affine_transform(a0,[kx,0,0,ky,-x0*kx-dx,-y0*ky-dy])
            M='MN-%07d'%i
            if not p.is_valid:invalid.append(M);p=sh.make_valid(p)
            if p.intersects(clip):
                need(not p.is_empty and p.area>0,'empty inventory')
                raw[M]=dict(geographic=g,metadata=row['properties'],projected=sh.to_geojson(p),line=i)
                result[M]=p
    save(out/'reference.json',dict(inputs=receipt,origin=params,offset=off,geographic_bounds=[x1,y1,x2,y2],unit='m',features=n,overlap_bbox=window,types=types,invalid=invalid,objects=raw))
    return result
def scores(ref,plans,clip):
    rows=[];inside=clip.buffer(-5.,join_style='mitre')
    for mode,hyp in plans.items():
        for policy in ('interior','inclusive'):
            domain=inside if policy=='interior'else clip
            within=domain.covers if policy=='interior'else domain.intersects
            a={k:q for k,q in ref.items()if within(q)}
            b={k:q for k,q in hyp.items()if within(q)}
            # Keep the cohort unchanged for translation sensitivity.
            for x,y in [(0,0),(-2,0),(2,0),(0,-2),(0,2)]:
                hypotheses={k:affinity.translate(q,xoff=x,yoff=y)for k,q in b.items()}
                for threshold in ([.25,.5,.75]if not(x or y)else [.5]):
                    r=pair(a,hypotheses,threshold)
                    rows.append(dict(mode=mode,scope=policy,x=x,y=y,excluded_ref=sorted(set(ref)-set(a)),excluded_model=sorted(set(hyp)-set(b)),**r))
    return rows
def run():
    need(os.environ.get('SITE')=='plymouth','using wrong local grid')
    binding=locked(P2);out=P2/'assessment/external';out.mkdir(parents=True,exist_ok=True)
    for s in load(ROOT/'result.json')['scenes']:
        need(load(P2/'analysis/joint'/s/'result.json')['locked']==binding,'unlocked joint trial')
    begin=time.monotonic();pr=load(P/'outdoor/jobs/plymouth/first/alignment.json')['projection'];job=load('job.json')
    import scene
    h,w=scene.data('plymouth')[4]['src'].shape
    clip=sh.box(0.,0.,.5*w,.5*h)
    ref=read_mn(out,clip,pr,job['offset'])
    print('REFERENCE ONLY',w,h,'records',len(ref),round(time.monotonic()-begin,2),flush=True)
    items=load(P2/'assessment/rows.json');ply=[a for a in items if a['site']=='plymouth']
    old={a['id']:sh.from_geojson(a['prior_outline'])for a in ply}
    new={a['id']:sh.from_geojson(a['outline'])for a in ply}
    diag=load(P2/'assessment/plymouth/state.json')['diagnostics']
    add={z['id']:sh.from_geojson(load(P2/z['source'])['plan'])for z in diag if z['type']=='accessory'}
    need(set(new)==set(old) and not set(add)&set(old),'inventory collision')
    plans=dict(before11=old,after13=new,hypothetical={**new,**add})
    rows=scores(ref,plans,clip)
    for r in rows:
        if r['x']==r['y']==0:
            print(r['mode'],r['scope'],r['threshold'],r['paired'],r['reference'],r['predictions'],flush=True)
    nominal=[r for r in rows if r['x']==r['y']==0 and r['threshold']==.5]
    delta={}
    for scope in ('interior','inclusive'):
        q=[r for r in nominal if r['scope']==scope]
        a,b,c=[{x:y for x,y,_ in r['pairs']}for r in q]
        delta[scope]=dict(new_reference=sorted(b.keys()-a.keys()),lost_reference=sorted(a.keys()-b.keys()),swapped=[k for k in sorted(a.keys()&b.keys())if a[k]!=b[k]],
             hypothetical_additions={k:c[k]for k in sorted(c.keys()-b.keys())},hypothetical_applications={k:v for k,v in c.items()if v in add})
    save(out/'results.json',dict(locked=binding,source='Microsoft US Building Footprints, Minnesota (legacy usbuildings-v2), ODbL',control='Plymouth only, other sites unknown',grid=clip.bounds,
         elapsed=time.monotonic()-begin,supplement_ids=sorted(add),change=delta,variants=rows,unknown_original_ids=len(items)-len(ply)))
    table(out/'comparison.csv',[{k:v for k,v in r.items()if k!='pairs'}for r in rows])
    table(out/'matches.csv',[dict(scope=q['scope'],method=q['mode'],reference=i,model=j,iou=val)for q in nominal for i,j,val in q['pairs']])
    print('ADJUSTMENTS',delta,'lock',binding)
if __name__=='__main__':run()
