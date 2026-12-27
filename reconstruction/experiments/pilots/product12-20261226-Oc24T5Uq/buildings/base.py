"""Base exchange output. Rebuild in a fresh private directory, then publish each completed site."""
from coarse import *
def f32(v):
    return v.astype('f4').astype('f8')
def regular_groups(v,f,degrees=.75,source_ids=None):
    area=normal(v,f);norm=area/np.maximum(np.linalg.norm(area,axis=1,keepdims=True),1.e-15)
    role=np.where(norm[:,2]>.12,1,np.where(norm[:,2]<-.12,3,2))
    ordered=np.sort(f,axis=1)
    e,ix,c=edges(f);need((c==2).all(),'group topology')
    edgefaces=np.argsort(ix).reshape(-1,2)//3
    p,q=edgefaces.T
    keep=(role[p]==role[q])&((norm[p]*norm[q]).sum(1)>np.cos(np.radians(degrees)))
    if source_ids is not None:keep&=source_ids[p]==source_ids[q]
    mat=coo_matrix((np.ones(keep.sum(),'u1'),(p[keep],q[keep])),shape=(len(f),)*2)
    n,g=connected_components(mat,directed=False)
    first=np.full(n,len(f));np.minimum.at(first,g,np.arange(len(f)))
    label=role[first]
    groups={i+1:('roof','wall','base')[kind-1]+'_%04d'%(i+1)for i,kind in enumerate(label)}
    return g+1,groups,dict(zip(('roof','wall','base'),np.bincount(label,minlength=4)[1:].tolist()))
def repair(v,f,source,method):
    # Resolve degeneracies of the actual exported precision only.
    v0=v;f0=f
    q=f32(v)
    e,i=np.unique(q,axis=0,return_inverse=True)
    if len(e)!=len(q):
        ff=i.reshape(-1)[f]
        good=(np.diff(np.sort(ff,axis=1),axis=1)>0).all(1)
        x,y=compact(e,ff[good]);z=check(x,y,False)
        if z['ok']:
            method['floating_repair']=dict(kind='weld identical float32 positions and remove collapsed faces',
                vertex_max_delta_m=float(np.max(np.linalg.norm(q-v,axis=1))),removed=int((~good).sum()))
            v,f=x,y
        else:
            # Disjoint physical components may touch only at their corner. A
            # submillimetre grid is applied to the INPUT before a fresh solid union.
            x,y=parts(source);w=np.round(x,4);v,f,_=manifold_join(w,y)
            method['floating_repair']=dict(kind='input precision union',grid_m=.0001,
                vertex_max_delta_m=float(np.max(np.linalg.norm(x-w,axis=1))))
    q=check(v,f,True);z=check(f32(v),f,True)
    if (not q['ok'] or not z['ok'] or q['duplicate_positions']or z['duplicate_positions']):
        # Rebuild on a bounded grid after import-rounding interference. Every
        # unsuccessful resolution is recorded and is never accepted on flags alone.
        pre=[];method['precision_failures']=pre
        for scale in (.00005,.0001,.00025,.0005):
            pre.append(dict(double=q,single=z))
            try:
                xs=[(np.rint(a/scale)*scale,b)for a,b in source]
                x,y,_=shell(xs)
                w=f32(x);t,inv=np.unique(w,axis=0,return_inverse=True)
                h=inv.reshape(-1)[y]
                h=h[(np.diff(np.sort(h,axis=1),axis=1)>0).all(1)]
                t,h=compact(t,h)
                ok=check(t,h)
                if ok['ok']and not ok['duplicate_positions']:
                    v,f,q,z=t,h,ok,ok
                    method['floating_repair']=dict(kind='precision union and weld',grid_m=scale,
                      input_vertex_max_delta_m=max(float(np.max(np.linalg.norm(a-b,axis=1)))for (a,_),(b,_)in zip(source,xs)))
                    break
                q=z=ok
            except Exception as failure:pre[-1]['error']=repr(failure)
    need(q['ok'] and z['ok'],('strict check',q,z))
    need(not q['duplicate_positions']and not z['duplicate_positions'],'residual coincidences')
    return v,f,q,z
def metadata(s,x,site):
    d=x['props']
    return dict(key=x['key'],name=x['name'],role=d.get('role',d.get('group')),
        parent=d.get('parent_id',d.get('object_id')),source=d.get('source','inferred'),
        group=d.get('group'),faces=x['faces'],frames=d.get('parent_frames',d.get('frame_ids')),method=d.get('method'),
        original_status=d.get('status'),tags=x.get('face_attributes',{}),layer=x['layers'][0]if x['layers']else None)
def export(site,root):
    path,rec,groups,variants,inv,elev=inputs(site)
    work=root/'base'/site;work.mkdir(exist_ok=False,parents=True)
    candidates=root/'suspect'/site
    need(rec['sha256']==sha(Path(rec['file'])),('source changed',site))
    output=[];excluded=[];groupcount=Counter()
    with np.load(path/'raw.npz',allow_pickle=False)as z:
        for uid,xx in variants.items():
            vf=[pull(z,x)for x in xx];v,f=parts(vf)
            meta=dict(source=rec['file'],sha256=rec['sha256'],parts=[metadata(path,x,site)for x in xx],reason='upstream identity uncertain, preserved outside production')
            put(root/'suspect',site,uid,'other',v,f,'concrete','unknown',meta=meta)
            excluded.append(dict(oid=uid,reason=meta['reason'],faces=len(f)))
        for uid,xx in sorted(groups.items()):
            vf=[pull(z,x)for x in xx];v,f,method=shell(vf,elev.get(uid))
            v,f,q,q32=repair(v,f,vf,method)
            kind=inv.get(uid,{}).get('category','building')
            if uid in elev:kind=elev[uid]['kind']
            cls='building'if kind=='building'else 'other'
            groupcount[kind]+=1
            ids,names,counts=regular_groups(v,f)
            pars=[metadata(path,x,site)for x in xx]
            meta=dict(source=rec['file'],source_sha256=rec['sha256'],input=path.name,source_key=uid,
                method=method['method'],construction=method,original_status=inv.get(uid,{}).get('status'),
                subtype=kind,parts=pars,group_names=names,group_counts=counts,quality=q,quality_float32=q32,
                origin='world XYZ in Blender native local metres',material_basis='coarse uncalibrated concrete proxy',
                source_note='Fitted or inferred mesh, no automatic observation upgrade. A triangulated elevated sheet has an inferred underside.',
                phased='unmodified ground contact pending terrain comparison')
            if uid in elev:
                meta.update(level=elev[uid])
            if uid in inv:
                meta.update(clipped=inv[uid]['clipped'],registered=inv[uid]['registered'])
            fn=put(root/'base',site,uid,cls,v,f,'concrete','inferred',groups=ids,meta=meta)
            readback=read(fn);need(np.array_equal(readback['v'],v)and np.array_equal(readback['f'],f)and np.array_equal(readback['groups'],ids),'exchange')
            row=dict(id=uid,kind=cls,subtype=kind,closed=q['ok'],closed_float32=q32['ok'],self_intersections=q['crossings'],tf32_crossings=q32['crossings'],
                source_parts=len(xx),group_count=len(names),n_v=len(v),n_f=len(f),method=method['method'],
                floating_repair=method.get('floating_repair'),trimmed_xy_m2=method.get('trimmed_xy_m2',0.),
                bbox=[v.min(0).tolist(),v.max(0).tolist()],sha256=sha(fn))
            output.append(row)
    need(len(output)==len(groups) and len(variants)==sum(i['category']=='suspect' for i in inv.values()),'no omissions')
    save(work/'ready.json',dict(site=site,source=rec['file'],source_sha256=rec['sha256'],raw_sha256=sha(path/'raw.npz'),
        n=len(output),counts=groupcount,objects=output,suspects=excluded,stage='P1 first pass, prior bases, terrain adhesion pending',scope='closed solid topology and strict crossing, no survey or physical claim'))
    print(site,len(output),groupcount,'suspects',len(variants))
    return output
if __name__=='__main__':
    root=M/sys.argv[1]
    need(root.parent.resolve()==M and not root.exists(),'new output required')
    root.mkdir()
    data=[]
    for site in SITES:
        rr=export(site,root);data.extend([dict(site=site,**x)for x in rr])
    records(root/'base.csv',data)
    save(root/'totals.json',dict(n=len(data),by_type=Counter(x['subtype']for x in data),mended=[x['site']+'/'+x['id']for x in data if x['floating_repair']]))
    print('total',len(data))
