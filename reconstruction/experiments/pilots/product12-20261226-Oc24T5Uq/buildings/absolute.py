"""Archive fixed-domain historical and post-swap modeled free-space conflicts.
Absolute does not require regression. Compare object-specific counts on the old and
jointly updated building scene; preserve the intervention policy as a separate field.
"""
from trials import *
def marks(c,q,j,entry,depth,face,mask):
    y,x=np.where(mask)
    if not len(x):return None
    e,cam,D,A,Q,ai=entry;xx=depth[y,x];d=D[y,x]
    X,ray=unproject(x,y,xx,e,cam);back=cam['C']+d[:,None]*ray
    n=normal(q['v'],q['f']);n/=np.linalg.norm(n,axis=1,keepdims=True)
    N=n[face[y,x]];angle=-np.sum(N*ray,axis=1)/np.linalg.norm(ray,axis=1)
    return X,back,np.full(len(x),j,'i4'),angle,d-xx,abs(N[:,2])<.12
def evaluate(k,old,live,info,t):
    q=old[k];x=live[k];c=fixed(q,t,info);reference(c,old)
    if all(v is old[n]for n,v in live.items()if n!=k):updated=c
    else:
        updated=dict(c);reference(updated,live)
    categories=['historical','current','added_vs_original_scene','added_vs_joint_neighbors']
    captures={n:[]for n in categories};counts=Counter();by_role=defaultdict(Counter);rows=[]
    for j,(entry,current)in enumerate(zip(c['reference'],updated['reference'])):
        e,cam,D,A,Q,ai=entry;B,bi=screen(x,e,cam,D.shape);R=current[4]
        valid=np.isfinite(D);a=valid&(A<Q);b=valid&(B<R);old=np.minimum(Q,A);new=np.minimum(R,B)
        da=a&(A<D-.5);db=b&(B<D-.5)
        newly=db&(B<old-.30);swapped=db&(B<np.minimum(R,A)-.30)
        lost=da&~db&(new>=D-.5)
        near0=a&(abs(A-D)<=.30);near1=b&(abs(B-D)<=.30)
        data=dict(valid=valid,old_first=a,live_first=b,old_near=near0,live_near=near1,
                  lost_near=near0&~near1,gained_near=near1&~near0,old_free=da,live_free=db,released=lost,
                  old_hit=valid&(abs(old-D)<=.30),live_hit=valid&(abs(new-D)<=.30),
                  added_vs_original_scene=newly,added_vs_joint_neighbors=swapped)
        row=Counter({name:int(w.sum())for name,w in data.items()});counts.update(row);by_role[e['role']].update(row)
        rows.append(dict(camera=e['i'],role=e['role'],counts=row))
        for name,mask in zip(categories,(da,db,newly,swapped)):
            if mask.any():
                source=q if name=='historical'else x
                z,f=(A,ai)if name=='historical'else(B,bi)
                captures[name].append(marks(c,source,j,entry,z,f,mask))
    out=dict(site=q['site'],id=k,adopted=x is not q,views=len(rows),fixed=c['description']['fixed_samples'],counts=counts,role=by_role,
             by_view=rows,patches={n:patches(z,c)for n,z in captures.items()})
    need(counts.get('valid',0)==out['fixed']['rays'],'changed valid denominator')
    return out
def record(ans):
    row=dict(site=ans['site'],id=ans['id'],adopted=ans['adopted'],**ans['counts'])
    for k,p in ans['patches'].items():
        for term in ('confirmed_far_rays','n_3view_cells','max_cells','max_rays','serious'):row[k+'_'+term]=p[term]
    return row
def run(s,root,source):
    b=inventory(s);live={**b,**inventory(s,source)}
    info=cache(s);t=Terrain(s);path=root/s
    need(not path.exists(),'new absolute audit')
    out=[]
    for k,q in b.items():
        if q['kind']!='building':continue
        r=evaluate(k,b,live,info,t);save(path/(k+'.json'),r);out.append(record(r))
    save(path/'ready.json',dict(site=s,terrain=t.version,base=str(BASE),overlay=str(source),rows=out))
    print(s,len(out),[(k,sum(v[k+'_serious']for v in out))for k in ('historical','current','added_vs_original_scene','added_vs_joint_neighbors')])
def total(path):
    all0=[]
    for s in SITES:all0+=load(path/s/'ready.json')['rows']
    records(path/'absolute.csv',all0)
    summary={}
    for s in ['all',*SITES]:
        a=[r for r in all0 if s=='all'or r['site']==s]
        fields=sorted(set().union(*(r.keys()for r in a))-{'site','id','adopted'})
        totals={k:sum(x.get(k,0)for x in a)for k in fields if '_max_'not in k}
        ids={f:[x['site']+'/'+x['id']for x in a if x[f]]for f in fields if f.endswith('_serious')}
        summary[s]=dict(n=len(a),adopted=sum(x['adopted']for x in a),totals=totals,affected_ids=ids)
    save(path/'summary.json',dict(scope='Targets and overlapping camera crops; never a count of independent rays. Historical/current use all first surfaces >0.5m ahead of valid training depths. Added requires >0.3m shorter path than old scene or same new neighbors with target reverted. Building and auxiliary surfaces only.',sites=summary))
if __name__=='__main__':
    folder=M/sys.argv[1];source=M/sys.argv[2]
    if len(sys.argv)<=3:total(folder)
    else:
        for s in sys.argv[3:]:run(s,folder,source)
