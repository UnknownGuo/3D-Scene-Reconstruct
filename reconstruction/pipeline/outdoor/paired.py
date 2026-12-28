"""Sensitivity under resizing. Same cameras and global metric origin required. Never load public holdouts."""
from coreio import *
from ingest import verified,Counter
from scipy.optimize import linear_sum_assignment
import shapely as sh
from shapely.affinity import translate
from scipy.spatial.distance import cdist
from product import provenance
kinds=['building','vehicle','tree']
def start(key,variant,run='first'):
    trial=X/'sensitivity'/key/variant
    spec=load(trial.parent/'plan.json')
    require(variant in spec['variants'][1:] and trial.is_dir(),'unknown variant')
    base=path_for(key,run)
    src,frames=verified(base);cur,children=verified(trial)
    require(src['origin']==cur['origin'] and spec['parent']==src['digest'],'different geo origins')
    require([r['name'] for r in frames]==spec['shutter_times']==[r['name'] for r in children],'need identical frames')
    require(all(r['sha256']==t['parent_sha'] and t['role']=='model' for r,t in zip(frames,children)),'different times or roles')
    dest=path_for('pair_'+key+'_'+variant,run);dest.mkdir(parents=True,exist_ok=True)
    with exclusive(dest,'pair'):
        spec0=dict(paired=key,variant=variant,source=src['digest'],child=cur['digest'],cameras=sha(trial/'alignment.json'),code=provenance(),program=sha(__file__),rule=sha(X/'RESOLUTION.md'))
        if (dest/'link.json').exists():require(load(dest/'link.json')==spec0,'changed sensitivity source')
        else:save(dest/'link.json',spec0)
        # Same image and reconstruction digest. Add only descriptive fields needed by reporting.
        record=dict(cur,key=dest.parent.name,counts=dict(model=len(frames)),resolutions=Counter(f"{r['w']}x{r['h']}" for r in children))
        if (dest/'source.json').exists():require(load(dest/'source.json')==record,'changed derivatives')
        else:save(dest/'source.json',record)
        for file in ['alignment.json','features.json','matches.db','matches.json','metric','models.json','photos','sparse']:
            p=dest/file
            if not p.exists():p.symlink_to(trial/file)
            require(p.resolve()==(trial/file).resolve(),'bad inherited resource')
        child,photos=verified(dest)
        require(load(dest/'models.json')['source']==child['digest'],'sparse alignment')
        log('paired',dest,len(photos),record['resolutions'])


def coordinate(value, *, origin=False):
    raw = np.asarray(value, dtype=object)
    require(raw.shape in ([(2,)] if origin else [(2,), (3,)])
            and all(isinstance(v, (int, float, np.integer, np.floating))
                    and not isinstance(v, (bool, np.bool_)) and math.isfinite(v) for v in raw),
            "invalid pairing coordinate")
    return raw[:2].astype(float)


def associate(kind,a,b,oa,ob):
    require(kind in kinds,'class')
    paired=[]
    va={};vb={}
    for rows,out in [(a,va),(b,vb)]:
        for r in rows:
            if r['cls']==kind and r['status']!='candidate':
                require(r['id'] not in out,'duplicate id')
                out[r['id']]=r
    # The solver breaks exact ties by its matrix indices. Canonical IDs
    # retain the existing objective even for arbitrarily close costs.
    va, vb = (dict(sorted(records.items())) for records in (va, vb))
    one=list(va);two=list(vb)
    oa, ob = coordinate(oa, origin=True), coordinate(ob, origin=True)
    pa = np.array([coordinate(t.get("center")) for t in va.values()]).reshape(-1,2) + oa
    pb = np.array([coordinate(t.get("center")) for t in vb.values()]).reshape(-1,2) + ob
    require(np.isfinite(pa).all() and np.isfinite(pb).all(), "nonfinite pairing inputs")
    if one and two:
        dist=cdist(pa,pb)
        require(np.isfinite(dist).all(), "nonfinite pairing distance")
        val=np.zeros_like(dist)
        if kind=='building':
            aa=[translate(sh.from_geojson(t['polygon']),*oa) for t in va.values()]
            bb=[translate(sh.from_geojson(t['polygon']),*ob) for t in vb.values()]
            tr=sh.STRtree(bb)
            for j,r in enumerate(aa):
                for k in tr.query(r,predicate='intersects'):
                    val[j,k]=r.intersection(bb[k]).area/max(r.union(bb[k]).area,1e-8)
            good=val>=.25
        else:
            bound=2. if kind=='vehicle' else 2.5
            good=dist<=bound
            val=np.maximum(0.,1-dist/bound)
        score=np.where(good,min(len(pa),len(pb))+1+val,0.)
        for r,c in zip(*linear_sum_assignment(-score)):
            if not good[r,c]:continue
            x,y=one[r],two[c];i,j=va[x],vb[y]
            paired.append(dict(original=x,variant=y,center=dist[r,c],iou=val[r,c] if kind=='building' else None,
                height_change=(j['top']-j['bottom'])-(i['top']-i['bottom']) if all(('top' in v and 'bottom' in v) for v in [i,j]) else None))
    na=set(one)-{r['original'] for r in paired};nb=set(two)-{r['variant'] for r in paired}
    return dict(original=len(one),variant=len(two),matched=len(paired),unpaired_original=sorted(na),unpaired_variant=sorted(nb),pairs=paired,center=stats([t['center'] for t in paired]),footprint_iou=stats([t['iou'] for t in paired if t['iou'] is not None]))
def common(aa,bb,oa,ob):
    shift=np.subtract(oa,ob)[::-1]*2
    require(np.allclose(np.round(shift),shift),'subpixel grid shift')
    obs=lambda a:np.isin(a['src'],[1,3])
    na=obs(aa);nb=obs(bb)
    y,x=np.where(na);iy,ix=y+int(round(shift[0])),x+int(round(shift[1]))
    ok=(iy>=0)&(iy<nb.shape[0])&(ix>=0)&(ix<nb.shape[1])
    sub=np.flatnonzero(ok)
    sel=sub[nb[iy[sub],ix[sub]]]
    r=(y[sel],x[sel]);s=(iy[sel],ix[sel]);n=len(sel)
    a,b=aa['cls'][r],bb['cls'][s];both=(a>0)&(b>0)
    dz=abs(aa['h'][r]-bb['h'][s]);require(np.isfinite(dz).all(),'non-finite observation')
    return dict(first=na.sum(),second=nb.sum(),shared=n,iou=n/max(1,na.sum()+nb.sum()-n),abs_dh=stats(dz),dh_gt50=int((dz>.5).sum()),both_classified=both.sum(),agreement=float((a[both]==b[both]).mean()) if both.any() else None)
def compare(base,var):
    one=[];two=[]
    for path,ls in [(base,one),(var,two)]:
        ext=load(path/'geometry/extent.json');land=path/'assembly/land.npz'
        inv=load(path/'assembly/inventory.json')
        require(load(path/'diagnostics/health.json')['sha']==sha(path/'assembly/Scene.blend') and sha(path/'assembly/inventory.json')==load(path/'assembly/coarse.json')['inventory'],'scene changed')
        ls.extend((np.asarray(ext['bounds'])[[0,2]],{k:v for k,v in np.load(land).items() if k in ['h','src','cls']},inv,ext))
    x,a,L,u=one;y,b,R,v=two
    require(u['metric']==v['metric'] and u['spacing']==v['spacing']==.5,'incompatible origins')
    require({r['name'] for r in load(base/'source.json')['files'] if r['role']=='model'}=={r['name'] for r in load(var/'source.json')['files'] if r['role']=='model'},'different training times')
    return dict(reference=str(base),derived=str(var),reference_cloud=u['points'],derived_cloud=v['points'],ground=common(a,b,x,y),objects={k:associate(k,L,R,x,y) for k in kinds},
        visible=load(var/'diagnostics/health.json')['visible'],digest=sha(var/'assembly/Scene.blend'))
def evaluate(key,variant):
    target='pair_'+key+'_'+variant
    root=path_for(target)
    require(load(root/'link.json')['source']==load(path_for(key)/'source.json')['digest'],'source drift')
    record={}
    for batch in ['first','lo02']:
        d=compare(path_for(key,batch),path_for(target,batch))
        log('same frames',batch,d['ground'],d['visible'])
        record[batch]=d
    file=X/'sensitivity'/key/('compare-'+variant+'.json')
    save(file,record)
if __name__=='__main__':
    operation,key,variant=sys.argv[1:]
    if operation=='prepare':start(key,variant)
    elif operation=='eval':evaluate(key,variant)
    else:raise ValueError('operation')
