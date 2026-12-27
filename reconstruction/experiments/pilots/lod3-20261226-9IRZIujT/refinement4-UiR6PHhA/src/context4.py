"""Post-freeze attribution of the *same* review rays to model layers, foreground and saturation.
No selection, rescore or mutation of any geometry or nominal measurement."""
from aggregate4 import *
from collections import defaultdict
cv2.setNumThreads(1)
def context(hosts,omit):
    v=[];f=[];n=0
    for name,g in hosts.items():
        if name==omit:continue
        v.append(g['v']);f.append(g['f']+n);n+=len(g['v'])
    if not f:return None
    return np.vstack(v),np.vstack(f)
def classify(gain,previous,current):
    # -2 purple for both capped, -1 rust for a larger residual, 1 teal for smaller.
    s=np.zeros(gain.shape,dtype='i1')
    s[gain>.025]=1;s[gain<-.025]=-1;s[(previous>=2)&(current>=2)]=-2
    return s
def image(k,cam,r,y,x,cat):
    a,b,w,h=r['crop'];im=cam.image(r['name'])[b:h,a:w].copy()
    colors=np.array([[164,104,165],[47,76,222],[132,220,244],[146,222,27]],dtype='f')
    im[y,x]=np.rint(.16*im[y,x]+.84*colors[cat+2]).clip(0,255).astype('u1')
    p=asset(k)/'residual.webp';webp(p,im)
    return digest(p)
def run(k,label,cam,surround,out,seal):
    path=locations(label,k)/'attribution.json';record=locations(label,k)/'assessment.json'
    if path.exists():
        tx=load(path)
        if tx['measurement']==digest(record)and (not tx['image']or tx['image']==digest(asset(k)/'residual.webp')):return tx
    rep=load(record);m=rep['metrics']['union'];n=m['pixels']
    result=dict(key=k,measurement=digest(record),image=None,pixels=n)
    if not n:write(path,result);return result
    a,g,obs=read_assembly(out,seal,k);orig=base(k);old=old_assembly(k)
    raw=make(orig,[]);prev=make(orig,old)if old else raw
    deck=make(change(orig,a['deck']),[])if a['deck']else raw
    latest=make(g,obs)if obs else raw
    facade=np.array([o['kind']in WALL for o in obs],bool)
    kinds=sorted({o['kind']for o in obs}|{'prev_'+o['kind']for o in old}|{'host'})
    ik={name:j for j,name in enumerate(kinds)}
    before_map=np.int32([ik['prev_'+o['kind']]for o in old]);current_map=np.int32([ik[o['kind']]for o in obs])
    by_kind=Sums(len(kinds),4);by_block=Sums(2,4);cell=Counter();front=back=0
    nominal=rep['picked']['i']
    selected=next((row for row in rep['views']if row['i']==nominal and row['pixels'][0]),None)
    if not selected:selected=max(rep['views'],key=lambda r:r['pixels'][0])
    counts=0
    for row in rep['views']:
        if not row['pixels'][0]:continue
        C=camera_read(cam,dict(row,role='review'));z=C['z'];samples={}
        def project(sc):
            if id(sc)not in samples:samples[id(sc)]=render(C,sc)
            return samples[id(sc)]
        d0,_=project(raw);d3,i3=project(prev);dd,_=project(deck);d4,i4=project(latest)
        dep=[d0,d3,dd,d4]
        mask=mask_evaluate(z,dep,i3,i4,facade)[0];y,x=np.where(mask)
        need(len(y)==row['pixels'][0],'ray set changed')
        point=[d[mask]for d in dep];ref=z[mask]
        vals=[err(d,ref)for d in point]
        owned=np.full(len(y),ik['host'],'i')
        for ids,remap in ((i3[mask],before_map),(i4[mask],current_map)):
            active=ids>=0;owned[active]=remap[ids[active]]
        by_kind.add(owned,vals)
        occluded=np.zeros(len(y),'i')
        if surround is not None:
            clip=pixelcheck.render(C,*surround)[0][mask]
            first=np.minimum.reduce(point)
            occluded=(clip+.20<first).astype('i')
        by_block.add(occluded,vals)
        symbols=classify(vals[1]-vals[3],vals[1],vals[3]);d=point[3]
        front+=int((np.isfinite(d)&(d-ref>2.)).sum());back+=int((np.isfinite(d)&(d-ref< -2.)).sum())
        for v,name in [(-2,'clipped'),(-1,'worse'),(0,'similar'),(1,'better')]:cell[name]+=int((symbols==v).sum())
        if selected['i']==row['i']:
            result['image']=image(k,cam,row,y,x,symbols);result['frame']=int(row['i'])
        counts+=len(y)
    pieces={name:by_kind.measures(j)for j,name in enumerate(kinds)if by_kind.pix[j]}
    need(counts==n==sum(cell.values())==by_block.pix.sum()==by_kind.pix.sum(),'all comparison pixels retained')
    for a0 in (by_kind,by_block):
        need(np.allclose(a0.err.sum(0),m['sum_abs2'],atol=1.e-6,rtol=1.e-8) and np.array_equal(a0.near.sum(0),m['near_counts']),'score mismatch')
    result.update(by_kind=pieces,foreground=by_block.measures(1),other=by_block.measures(0),change=cell,closer=front,further=back)
    need(result['image']is not None,'missing diagnostics')
    write(path,result)
    print(k,n,'neighbour',by_block.pix[1],'capped',cell['clipped'],'closer',front,'further',back,flush=True)
    return result
def full(label):
    out,seal=read_release(label);summary=load(D/'review'/label/'summary.json')
    need(summary['release']==digest(out/'locked.json'),'wrong evaluation')
    rows=[]
    for site in summary['sites']:
        cam=host(site);keys=[k for k in seal['keys']if k.split('/')[0]==site]
        bank={k:base(k)for k in keys}
        for k in keys:rows.append(run(k,label,cam,context(bank,k),out,seal))
        registered.Cameras.image.cache_clear();registered.Cameras.depth.cache_clear()
    z=[o for o in rows if o['pixels']]
    all_change=Counter()
    for r in z:all_change.update(r['change'])
    data=dict(rows=len(rows),scored=len(z),total=sum(all_change.values()),changes=all_change,foreground=collapse(r['foreground']for r in z),other=collapse(r['other']for r in z),closer=sum(r['closer']for r in z),further=sum(r['further']for r in z))
    need(data['total']==summary['summary']['metrics']['union']['pixels']==data['foreground']['pixels']+data['other']['pixels'],'cohort conservation')
    write(D/'review'/label/'attribution.json',data)
    print('ALL',len(rows),'scored',len(z),'same denominators',data['total'],'neighbour evidence',data['foreground']['pixels'],all_change)
if __name__=='__main__':full(sys.argv[1])
