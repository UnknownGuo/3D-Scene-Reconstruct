"""Fixed modeling-only diagnostic. Only runs after final, cohort-wide primary freeze.
Review is never fed back to any proposer, fitter, selector, or Blender generator."""
from ownership4 import read_release,read_assembly,write
from project4 import *
from decide4 import WALL
from collections import Counter
import traceback
BINS=('union','addition','visible_now','host_change','whole','common','wall','mounted')
METHODS=('lod22','v3','terrace_only','v4')
COLORS={'solar_thermal':'ffa433','pv_array':'31b5ff','glazed_roof':'31b5ff','tank':'ffc250'}
def color(group):
    key=group['kind']
    return np.array(list(bytes.fromhex(COLORS.get(key,'41ec9a'if key in WALL else 'ea74f1')))[::-1],dtype='f')
def old_assembly(k):
    r=readlist()[k];q=A/'jobs'/r['tag']/k
    need(digest(q/'delivery.json')==r['delivery'],'changed V3')
    doc=load(q/'delivery.json')
    need(doc['modeling_only']and not doc['formal']and digest(q/'assembly.json')==doc['outputs']['assembly.json'],'V3 delivery')
    return [o for o in load(q/'assembly.json')['objects']if o['active']]
def locations(label,k):
    need(k in readlist(),'unknown building')
    return D/'review'/label/k
def asset(k):return D/'report'/'assets'/k.replace('/','_')
def webp(p,image,limit=1640):
    h,w=image.shape[:2]
    if max(h,w)>limit:
        s=limit/max(h,w);image=cv2.resize(image,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    p.parent.mkdir(parents=True,exist_ok=True)
    need(cv2.imwrite(str(p),image,[cv2.IMWRITE_WEBP_QUALITY,92]),'web image')
def paint(im,z,ids,objs,bare=None):
    out=im.copy()
    if bare is not None:
        mask=altered(bare,z)&(ids<0)
        out[mask]=.77*out[mask]+.23*np.float32([78,229,241])
    visible=ids>=0
    if visible.any():
        palette=np.stack([color(o)for o in objs])
        edge=np.zeros_like(ids,dtype=bool)
        edge[1:]|=ids[1:]!=ids[:-1];edge[:-1]|=ids[1:]!=ids[:-1]
        edge[:,1:]|=ids[:,1:]!=ids[:,:-1];edge[:,:-1]|=ids[:,1:]!=ids[:,:-1]
        alpha=(.23+.69*edge[visible])[:,None]
        out[visible]=np.rint((1-alpha)*im[visible]+alpha*palette[ids[visible]]).clip(0,255).astype('u1')
    return out
def summarize(s):
    return {n:s.measures(i)for i,n in enumerate(BINS)}
def mask_evaluate(z,depths,ids3,ids4,facade):
    before,old,deck,now=depths;valid=hits(z)
    v3=ids3>=0;v4=ids4>=0;add=v3|v4;host=altered(before,deck)
    union=(add|altered(before,now)|host)
    all_visible=np.isfinite(before)|np.isfinite(old)|np.isfinite(now)
    wall=np.zeros_like(valid)
    if v4.any():wall[v4]=facade[ids4[v4]]
    return [m&valid for m in [union,add,v4,host,all_visible,v3&v4,wall,v4&~wall]]
def camera_read(cam,row):
    n=row['name']
    need(cam.index[n]==row['i']and views.get_role(n)==row['role']=='review','wrong review role')
    cam.need_rgb=False;C,_=cam.read(dict(raw=n,crop=row['crop']))
    return C
def acquire(k,cam,label,out,seal):
    dst=locations(label,k);path=dst/'assessment.json';identity=digest(out/'locked.json')
    if path.exists():
        loaded=load(path)
        if loaded['release']==identity and all((asset(k)/n).exists()and h==digest(asset(k)/n)for n,h in loaded['media'].items()):return loaded
    a,g,models=read_assembly(out,seal,k);orig=base(k);old=old_assembly(k)
    need(a['source_plan']['lineage']['mesh']==digest(DATA/k/'base.npz'),'base geometry')
    meta=load(DATA/k/'source.json');need(digest(DATA/k/'source.json')==a['inputs']['source.json'],'frame roles')
    rows=[o for o in meta['framebook']if o['role']=='review']
    # All candidates and apertures are fixed at this point.
    raw=make(orig,[]);prev=make(orig,old)if old else raw
    stage=make(change(orig,a['deck']),[])if a['deck']else raw
    recent=make(g,models)if (models or a['deck'])else raw
    facade=np.array([o['kind']in WALL for o in models],bool)
    sums=Sums(len(BINS),4);groups=Sums(len(models),4)
    candidate=None;measure=[];class0=Counter()
    def frame(row,C,photo=False):
        nonlocal candidate
        samples={}
        def draw(s):
            if id(s)not in samples:samples[id(s)]=render(C,s)
            return samples[id(s)]
        d0,_=draw(raw);d3,idx3=draw(prev);dd,_=draw(stage);d4,idx4=draw(recent)
        mask=idx4>=0;visible=np.unique(idx4[mask])
        coverage=int(np.isfinite(d0).sum())
        # Demonstration frame selection uses projected counts, with no review error or manual ranking.
        quality=(len(visible)**.5)*(max(1,mask.sum())**.5)+.003*coverage if models else coverage
        if candidate is None or candidate[0]<quality:
            candidate=(quality,row,idx4.copy(),d4.copy(),d0.copy(),coverage,C.get('rgb') if photo else None)
        if photo:return
        z=C['z'];depths=[d0,d3,dd,d4];masks=mask_evaluate(z,depths,idx3,idx4,facade)
        count=[int(m.sum())for m in masks];misses=[int((masks[0]&~hits(d)).sum())for d in depths]
        for i,m in enumerate(masks):
            if not count[i]:continue
            errors=[err(d[m],z[m])for d in depths]
            sums.add(np.full(count[i],i,'i'),errors)
        if masks[2].any():
            m=masks[2];groups.add(idx4[m],[err(d[m],z[m])for d in depths])
        measure.append(dict(i=row['i'],name=row['name'],crop=row['crop'],pixels=count,misses=misses,
             visible=[models[i]['id']for i in visible],depth=cam.receipts[row['name']]['depth']))
    for row in rows:frame(row,camera_read(cam,row))
    if not rows:
        for row,C in primary(DATA/k,False):frame(row,C,True)
    need(candidate is not None,'no display view')
    _,row,ids,dep,before,n,photo=candidate
    if photo is None:
        x,y,w,h=row['crop'];photo=cam.image(row['name'])[y:h,x:w]
    need(photo.shape[:2]==dep.shape,'color resolution')
    shot=asset(k);webp(shot/'photo.webp',photo)
    webp(shot/'overlay.webp',paint(photo,dep,ids,models,before))
    media={n:digest(shot/n)for n in ['photo.webp','overlay.webp']}
    visible=np.unique(ids[ids>=0])
    obs=[dict(id=o['id'],kind=o['kind'],measure=groups.measures(i))for i,o in enumerate(models)]
    pick=dict(role='review'if rows else'primary',i=row['i'],crop=row['crop'],visible=len(visible),pixels=int((ids>=0).sum()),
              area=n,image_hash=cam.hash[row['name']])
    record=dict(key=k,release=identity,methods=METHODS,bins=BINS,metrics=summarize(sums),views=measure,nviews=len(rows),
                picked=pick,media=media,per_object=obs,count3=len(old),count4=len(models),formal=False,
                old_kinds=Counter(o['kind']for o in old),new_kinds=Counter(o['kind']for o in models))
    need(sum(x['measure']['pixels']for x in obs)==record['metrics']['visible_now']['pixels'],'group sums')
    need(set(v['i'] for v in measure)==set(o['i']for o in rows),'view completeness')
    write(path,record)
    print(now(),k,len(old),'->',len(models),'views',len(rows),'union',record['metrics']['union']['pixels'],flush=True)
    return record
def run(label,subset):
    out,seal=read_release(label)
    keys=list(seal['keys']);need(not subset or all(t in keys or any(k.split('/')[0]==t for k in keys)for t in subset),'unknown selection')
    keys=[k for k in keys if not subset or k in subset or k.split('/')[0]in subset]
    failures=[]
    for s in sorted({k.split('/')[0]for k in keys}):
        cam=host(s)
        for k in keys:
            if not k.startswith(s+'/'):continue
            try:acquire(k,cam,label,out,seal)
            except Exception as exc:failures.append(k);print('FAILED',k,exc,traceback.format_exc())
        registered.Cameras.image.cache_clear();registered.Cameras.depth.cache_clear()
    need(not failures,failures);print('REVIEW COMPLETE',len(keys))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
