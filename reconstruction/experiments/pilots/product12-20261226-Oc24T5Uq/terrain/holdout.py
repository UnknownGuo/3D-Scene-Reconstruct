"""Fixed directional and blocked terrain holdouts, including noisy and cleaned denominators."""
from mesh import corners
from sources import *
from solve import estimate,X3
from dataclasses import replace
from sampler import Terrain
import sys,time
base=QA/'height'
G={2:'hard',4:'green_cover',5:'soil'}
M=('stripe_x','stripe_y','hole_3m','hole_6m')
def population(site,a):
    raw=(a.observed&np.isin(a.cls,list(G))&np.isfinite(a.z)&~a.obj&~np.isfinite(a.level))
    q=S/site/'case.json'
    if q.exists():
        p=R/load(q)['coarse']/'guards.npz';guards=np.load(p)
        bad={k:guards[k].astype(bool) for k in ['split','modes','veh','bad']}
        meta=dict(source=str(p),sha256=sha(p),mask='split, modes, veh, bad and pre-existing terrain quarantine')
    else:
        p=A/'checks/replacement.npz';d=A/'work/A/base.npz'
        bad={'risk':(np.load(p)['risk']&6)>0,'cars':np.load(d)['cars'].astype(bool)}
        meta=dict(source=str(p),sha256=sha(p),mask='risk flags 2 or 4, cars, pre-existing support logic. No six-scene split mask exists in this adapter')
    bad['unstable']=a.unstable
    good=raw.copy();ex={}
    for k,m in bad.items():
        assert m.shape==a.shape
        ex[k]=dict(total_raw_flagged=int((raw&m).sum()),newly_excluded=int((good&m).sum()))
        good&=~m
    meta.update(groups=G,raw=int(raw.sum()),clean=int(good.sum()),exclusions=ex)
    return raw,good,meta
def mask(a,key):
    H,W=a.shape;y,x=np.ogrid[:H,:W]
    if key=='stripe_x':hold=np.broadcast_to((x%32==15)&(x<W-1),a.shape)
    elif key=='stripe_y':hold=np.broadcast_to((y%32==15)&(y<H-1),a.shape)
    else:
        b=6 if key=='hole_3m' else 12
        def row(v,n):
            offset=(40-b)//2
            return (v%40>=offset)&(v%40<offset+b)&((v//40)*40+offset+b<n)
        hold=row(y,H)&row(x,W)
    return hold,nd.binary_dilation(hold,X3)
def predict(a,hidden,good,strict):
    omit=hidden|(~good if strict else False)
    # Measured water levels in non-dry cells are kept as bank boundaries,
    # never as held-out observations. Remove all dry heights in the guard.
    skip=omit&~np.isfinite(a.level)
    q=replace(a,z=np.where(skip,np.nan,a.z),cap=np.where(omit,np.nan,a.cap),
        ray_cap=np.where(omit,np.inf,a.ray_cap) if a.ray_cap is not None and not strict else None,
        unstable=a.unstable|skip,observed=a.observed&~omit,src=np.where(skip,0,a.src),
        wheels={},deck=None)
    # Material hints and the known wet extent carry no held-out dry Z.
    assert not np.isfinite(q.z[hidden&~np.isfinite(a.level)]).any()
    z,w,e,m,g,md=estimate(q)
    lo,hi,side=corners(z,w,e,g)
    return .5*(np.where(side[:-1,:-1,2],hi[:-1,:-1],lo[:-1,:-1])+np.where(side[1:,1:,0],hi[1:,1:],lo[1:,1:]))
def metric(d):
    assert np.isfinite(d).all()
    if len(d)==0:return dict(n=0)
    y=abs(d);q=np.percentile(y,[50,85,90])
    return dict(n=len(d),bias_m=float(d.mean()),mae_m=float(y.mean()),p50_m=q[0],p85_m=q[1],p90_m=q[2],max_m=float(y.max()),above_30cm=int((y>.30).sum()),**dict(under_25_30cm=bool((q[1]<=.25)&(q[2]<=.3))))
def report(s):
    a=scene(s);raw,good,meta=population(s,a)
    T=Terrain(s);rows=[];t0=time.monotonic();summ={}
    zm=.5*(T.z[...,0]+T.z[...,2])
    for i,key in enumerate(M):
        h,guard=mask(a,key);r,c=np.where(h&raw)
        truth=a.z[r,c];direct=good[r,c];cat=a.cls[r,c]
        z=predict(a,guard,good,False)[r,c]
        w=predict(a,guard,good,True)[r,c]
        tile=(r//40)*(a.shape[1]//40+1)+c//40
        row=np.rec.fromarrays([np.full(len(r),i,'u1'),r.astype('i'),c.astype('i'),tile.astype('i'),cat,direct,truth,zm[r,c],z,w],names='method,r,c,tile,cls,clean,reference_m,as_built_m,held_m,direct_only_m')
        rows.append(row)
        hard=(cat==2)&direct
        summ[key]=dict(held_cells=int(h.sum()),guard_and_held=int(guard.sum()),direct=int(len(r)),clean=int(direct.sum()),windows=int(len(np.unique(tile[hard]))),hard=metric((z-truth)[hard]),direct_only=metric((w-truth)[hard]))
        print(s,key,'clean hard',hard.sum(),np.round([summ[key][k].get('p90_m',np.nan) for k in ['hard','direct_only']],3),'seconds',round(time.monotonic()-t0,1))
    path=base/(s+'.npz');np.savez_compressed(path,samples=np.concatenate(rows))
    dump(base/(s+'.json'),dict(terrain_sha=T.version,protocol=sha(O/'PROTOCOL.md'),samples_sha=sha(path),population=meta,summary=summ,methods=M))
def summary():
    data={s:np.load(base/(s+'.npz'))['samples'] for s in os.environ['SITES'].split()}
    allpts=np.concatenate(list(data.values()))
    groups={};tiles=[]
    for s,d in [*data.items(),('pooled',allpts)]:
        groups[s]={}
        for k,g in G.items():
            z=groups[s][g]={}
            for m,ix in {'profile':[0,1],'hole':[2,3],'combined':[0,1,2,3],**{k:[i]for i,k in enumerate(M)}}.items():
                hits=(d['cls']==k)&np.isin(d['method'],ix)
                raw=d[hits];v=d[hits&d['clean']]
                z[m]=dict(raw=metric(raw['held_m']-raw['reference_m']),clean=metric(v['held_m']-v['reference_m']),direct_only=metric(v['direct_only_m']-v['reference_m']),as_built=metric(v['as_built_m']-v['reference_m']))
            if s!='pooled':
                for ix,method in enumerate(M):
                    t=d[(d['cls']==k)&d['clean']&(d['method']==ix)]
                    if not len(t):continue
                    order=np.argsort(t['tile'],kind='stable');t=t[order]
                    split=np.flatnonzero(np.diff(t['tile'])!=0)+1
                    for block in np.split(t,split):
                        tiles.append(dict(site=s,method=method,group=g,tile=int(block['tile'][0]),**metric(block['held_m']-block['reference_m'])))
        print(s,*[(key,round(j.get('p85_m',0),4),round(j.get('p90_m',0),4),j['n']) for key,x in groups[s]['hard'].items() if key in ('profile','hole') for j in [x['clean']]])
    dump(base/'summary.json',groups)
    import csv
    with (base/'tiles.csv').open('w')as f:
        cw=csv.DictWriter(f,list(tiles[0]));cw.writeheader();cw.writerows(tiles)
if __name__=='__main__':
    for key in sys.argv[1:]:
        if key=='summary':summary()
        else:report(key)
