"""Preserve support XY and all superstructure. Only lower proven ground-facing rim vertices."""
from foundation_fit import *
def breakpoints(v,rim,t):
    a,b=v[rim.T];uv=(v[:,:2]-t.origin)/t.step
    coord=np.c_[uv,uv[:,0]-uv[:,1]]
    X,Y=coord[rim.T]
    ids=[np.arange(len(rim))]*2;alpha=[np.zeros(len(rim)),np.ones(len(rim))]
    for d in range(3):
        lo=np.minimum(X[:,d],Y[:,d]);hi=np.maximum(X[:,d],Y[:,d])
        begin=np.floor(lo).astype('i')+1;end=np.ceil(hi).astype('i')
        N=np.maximum(0,end-begin)
        it=np.repeat(np.arange(len(N)),N)
        if not len(it):continue
        tick=begin[it]+np.arange(len(it))-np.repeat(np.cumsum(N)-N,N)
        tx=(tick-X[it,d])/(Y[it,d]-X[it,d]);ok=(tx>1.e-10)&(tx<1.-1.e-10)
        ids.append(it[ok]);alpha.append(tx[ok])
    i=np.concatenate(ids);s=np.concatenate(alpha)
    xyz=a[i]+(b[i]-a[i])*s[:,None];floor=t(xyz[:,:2],side='low')
    need(np.isfinite(floor).all(),'rim out of domain')
    return i,s,xyz,floor
def lower(q,t):
    v,f=q['v'],q['f']
    if q['meta']['subtype'] not in ('building','canopy'):return q,dict(state='open below by design')
    surfaces=classify(v,f,t)
    keep=[r for _,r,k in surfaces if k['adjacent_to_low'] and k['area']>1.e-7]
    need(keep,('wall basis',q['site'],q['oid']))
    rim=np.vstack(keep)
    ids,s,xyz,floor=breakpoints(v,rim,t)
    gap=xyz[:,2]-floor;amount=np.zeros(len(rim))
    np.maximum.at(amount,ids,gap+.005)
    d=np.zeros(len(v));np.maximum.at(d,rim.ravel(),np.repeat(amount,2))
    u=v.copy();u[:,2]-=d
    moved=d>0
    if not moved.any():
        re=q['meta']['quality'];single=q['meta']['quality_float32']
    else:
        # All motion at the support rim. Side checks include the actual export precision.
        re=check(u,f,True);single=check(f32(u),f,True)
    status='prolonged'if moved.any()else 'already seated'
    i1,_,newxy,newfloor=breakpoints(u,rim,t)
    v32=f32(u);midpoints=samples(v32,rim,step=.1)
    gap32=midpoints[:,2]-t(midpoints[:,:2],side='low')
    qa=dict(state=status,profile='xy grid and diagonal breakpoints; lower side at paired steps',evidence='inferred',
        terrain=t.version,n_support=len(keep),n_soffit=len(surfaces)-len(keep),rim_segments=len(rim),sample_n=len(gap),
        above_m_0=float(gap.max()),above_m_1=float(np.max(newxy[:,2]-newfloor)),
        old_gaps=int((gap>.01).sum()),new_gaps=int((newxy[:,2]-newfloor>.01).sum()),
        translated_rim_vertices=int(moved.sum()),max_lowering_m=float(d.max()),embedded_m_p90=np.quantile(newfloor-newxy[:,2],.90),
        old_embedded_m_p90=np.quantile(floor-xyz[:,2],.90),max_gap_10cm_f32=float(np.nanmax(gap32)),closed=re['ok'],closed_float32=single['ok'])
    if not re['ok']or not single['ok']:
        qa.update(state='unsafe, left unchanged',attempt=re,attempt32=single);return q,qa
    if np.nanmax(gap32)>.005:
        i,ss,xx,zz=breakpoints(v32,rim,t)
        extra=np.zeros(len(rim));np.maximum.at(extra,i,xx[:,2]-zz+.005)
        delta=np.zeros(len(v));np.maximum.at(delta,rim.ravel(),np.repeat(extra,2))
        u[:,2]-=delta
        re=check(u,f,True);single=check(f32(u),f,True)
        need(re['ok'] and single['ok'],'precision adjustment')
        qa.update(additional_rounding_guard=float(delta.max()))
    meta=dict(q['meta'],quality=re,quality_float32=single,ground=qa,phased='ground contact at support rims; floors may overlap terrain below grade')
    ids,names,ct=regular_groups(u,f)
    meta.update(group_names=names,group_counts=ct)
    return dict(q,v=u,meta=meta,groups=ids),qa
def emit(path,q):
    return put(path,q['site'],q['oid'],q['kind'],q['v'],q['f'],q['mat'],q['evidence'],q['groups'],q['meta'])
def ground_site(site,src,dst,t):
    rows=[];idx=load(src/site/'ready.json');ids=idx['objects'];out=dst/site;out.mkdir(parents=True,exist_ok=False)
    for row in ids:
        name=row['id'];file=src/site/(name+'.npz');need(sha(file)==row['sha256'],'base changed')
        q=read(file);p,r=lower(q,t)
        if r['state'].startswith('unsafe'):print('failed',site,name,r)
        path=emit(dst,p);row['sha256']=sha(path);row['bbox']=[p['v'].min(0),p['v'].max(0)];row['group_count']=int(p['groups'].max())
        rows.append(dict(site=site,id=name,**r))
    idx.update(stage='base fitted to terrain',terrain_sha=t.version)
    save(out/'ready.json',idx)
    print(site,len(ids),sum(x['state']=='prolonged'for x in rows),'max_gap',max([x.get('above_m_1',0)for x in rows]or[0]))
    return rows
def process(root,terrain_dir):
    dst=root/'base';src=M/'pass2/base';need(root.parent.resolve()==M and not root.exists(),'fresh child')
    root.mkdir();rows=[]
    for s in SITES:
        t=Terrain(s,root=terrain_dir)
        save(root/(s+'.json'),r:=ground_site(s,src,dst,t));rows+=r
    save(root/'report.json',rows);records(root/'report.csv',rows)
    failed=[x for x in rows if x['state'].startswith('unsafe')];need(not failed,'non-valid repair')
    print('complete',len(rows),sum(x['state']=='prolonged'for x in rows))
if __name__=='__main__':process(M/sys.argv[1],P/'terrain'/sys.argv[2])
