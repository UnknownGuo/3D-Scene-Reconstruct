"""Exact manifold volume contact guard. No site or building override."""
from domains import *
def inventory(site,base=BASE):
    source={}
    for x in load(base/site/'ready.json')['objects']:
        p=base/site/(x['id']+'.npz')
        need(sha(p)==x['sha256'],'input changed')
        source[x['id']]=read(p)
    return source
def bbox(q):
    return np.array([q['v'].min(0),q['v'].max(0)])
def intersects(a,b):
    return ((a[0]<=b[1]).all()and(b[0]<=a[1]).all())
def pair(a,b,exact32=True):
    result={}
    for mode,cast in [('volume_m3',lambda v:v),('float32_m3',f32)]:
        if mode=='float32_m3'and not exact32:continue
        A=solid(cast(a['v']),a['f']);B=solid(cast(b['v']),b['f']);I=A^B
        need(I.status()==mf.Error.NoError and A.status()==mf.Error.NoError and B.status()==mf.Error.NoError,'intersection kernel')
        result[mode]=float(I.volume())
    tol=1.e-8
    return dict(a=a['oid'],b=b['oid'],**result,positive=bool(max(result.values())>tol),tolerance_m3=tol)
def check_neighbors(q,objs):
    a=bbox(q);probed=0;hits=[]
    for k,x in objs.items():
        if k==q['oid']:continue
        b=bbox(x)
        if not intersects(a+np.array([[-.0001],[.0001]]),b):continue
        probed+=1;r=pair(q,x)
        if r['positive']:hits.append(r)
    return dict(n_scene=len(objs),checked_pairs=probed,intersections=hits)
def feet(q,t):
    f,v=q['f'],q['v']
    low=[g for g,r,o in classify(v,f,t)if o['adjacent_to_low'] and o['area']>1.e-7]
    if not low:return sh.Polygon()
    points=v[f[np.concatenate(low)],:2]
    return sh.union_all(sh.polygons(points))
def materials(geom,t):
    result=dict(queried=0,road=0,wet=0)
    if geom.is_empty or geom.area<.0001:return result
    a,b,c,d=geom.bounds
    xy=np.stack(np.meshgrid(np.arange(a+.075,c,.15),np.arange(b+.075,d,.15)),axis=-1).reshape(-1,2)
    p=xy[sh.contains_xy(geom,*xy.T)]
    if len(p)>0:
        info=t.query(p);mat=info['mat'];stat=info['evidence'];m=stat=='observed'
        result.update(queried=len(p),road=int(np.sum(m&(mat=='asphalt'))),wet=int(np.sum(m&(mat=='water'))),proof=dict(Counter(stat.tolist())),material=dict(Counter(mat.tolist())))
    return result
def footprint(q,c):
    t=c['t']
    if 'foot'not in c:c['foot']=feet(c['q'],t)
    old=c['foot'];now=feet(q,t)
    a=now.difference(old);b=old.difference(now)
    return dict(old=old.area,new=now.area,added=a.area,retracted=b.area,added_ground=materials(a,t),released=materials(b,t))
def scan(objs):
    r=[];n=0
    pairs=list(objs.items());bb=[bbox(x) for k,x in pairs]
    for i,(k,x)in enumerate(pairs):
        for j,(l,y)in enumerate(pairs[:i]):
            if intersects(bb[i]+[[-.0001],[.0001]],bb[j]):
                p=pair(x,y);n+=1
                if p['positive']:r.append(p)
    return dict(n=len(objs),checked_pairs=n,intersections=r)
if __name__=='__main__':
    for s in SITES:
        out=scan(inventory(s));save(M/'contacts'/(s+'.json'),out)
        print(s,out['n'],out['checked_pairs'],len(out['intersections']),out['intersections'][:3])
