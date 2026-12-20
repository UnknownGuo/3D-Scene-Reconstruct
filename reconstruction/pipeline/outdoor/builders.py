"""Scene adapter for the existing V5 geometry, tree and vehicle functions. One scene per process."""
from observation import *
import shutil,contextlib,types
from collections import Counter
import terrain,objects,cars,seat,align,ridge,facade,transport,mesh_v5p
import shapely as sh
import trimesh
from votes import materials
def clone(module,**deps):
    # Bind only I/O dependencies. Keep the original process-global modules intact.
    table=vars(module).copy()
    for name,fn in list(table.items()):
        if isinstance(fn,types.FunctionType) and fn.__module__==module.__name__:
            copy=types.FunctionType(fn.__code__,table,fn.__name__,fn.__defaults__,fn.__closure__)
            copy.__kwdefaults__=fn.__kwdefaults__
            table[name]=copy
    table.update(deps)
    return types.SimpleNamespace(**{k:v for k,v in table.items() if not k.startswith('__')})
def scope(q,out):
    def scene(s,v):
        require(q.key==s,'scene not bound')
        return v
    def inputs(s):
        return tuple(arrays(scene(s,out)/(k+'.npz')) for k in ['grid','plane','land'])
    deps=dict(rect=lambda s:scene(s,q.bounds),folder=lambda s:scene(s,out),baseline=lambda s:scene(s,out),
              target=lambda s:scene(s,out),work=lambda s:scene(s,q.work),geo=q.geo,inputs=inputs,dets=q.dets,sites=(q.key,))
    ob=clone(objects,**deps)
    deps['data']=ob.data
    return types.SimpleNamespace(ob=ob,**{m.__name__:clone(m,**deps) for m in [terrain,cars,seat,align,ridge,facade,transport]})
def lower_under_roofs(g,p):
    """One independent predeclared candidate to avoid accepting broad roofs as terrain."""
    old=p['grade'];g0=old.copy();z=p['z'];good=p['good']
    m=np.maximum(g['aux']/255.,g['vote'])
    high=(m[:,:,0]>=.52)&(m[:,:,2]<.50)&good
    seeds=nd.binary_closing(high,iterations=3)
    lab,N=nd.label(seeds)
    changes=[]
    for j,sl in enumerate(nd.find_objects(lab),1):
        if sl is None or (lab[sl]==j).sum()<105:continue
        sl=tuple(slice(max(0,k.start-25),k.stop+25) for k in sl)
        roi=lab[sl]==j;valid=good[sl];P=m[sl];F=z[sl];base=g0[sl]
        dist=nd.distance_transform_edt(~roi)
        ring=(dist>=4)&(dist<=19)&valid&(P[:,:,0]<.3)&(P[:,:,2]<.34)&(P[:,:,6]<.4)&(P[:,:,5]<.3)&(np.abs(base-F)<1.)
        if ring.sum()<55:continue
        y,x=np.where(ring);c=np.mean(np.argwhere(roi),0)
        angle=np.sort(np.arctan2(y-c[0],x-c[1]))
        if np.max(np.diff(np.r_[angle,angle[0]+np.pi*2]))>np.pi:continue
        A=np.stack([(x-c[1])*.5,(y-c[0])*.5,np.ones(len(x))],1);b=F[ring]
        a=np.ones(len(b),bool)
        for _ in range(3):
            plane=np.linalg.lstsq(A[a],b[a],rcond=None)[0]
            a=abs(A@plane-b)<.55
            if a.sum()<24:break
        if a.sum()<max(.48*len(a),24) or np.linalg.norm(plane[:2])>.23:continue
        y,x=np.mgrid[0:len(F),0:F.shape[1]]
        hyp=(x-c[1])*.5*plane[0]+(y-c[0])*.5*plane[1]+plane[2]
        above=roi&valid&((F-hyp)>2.5)&((F-hyp)<130)
        if above.sum()<.48*roi.sum():continue
        edit=above&(base>hyp+.65)
        if edit.any():
            base[edit]=hyp[edit]
            changes.append(dict(cells=int(edit.sum()),support=int(a.sum()),slope=plane[:2],height=float(np.median((F-hyp)[above]))))
    return dict(p,grade=g0),changes
def floor_test(q,out):
    a=arrays(out/'land.npz')
    src=a['src'];wet=a['w']>0;observed=np.isin(src,[1,3])
    require(not (wet&(src>0)).any(),'land water collision')
    require(np.array_equal(np.isfinite(a['h']),src>0),'unknown height')
    require(np.allclose(a['h'][observed],a['a'][observed]),'measured height changed')
    return a
def render_only_fill(a,p):
    """Fill interior display gaps, leaving unsupported edges and unresolved water alone."""
    src=a['src'];wet=a['w']>0;here=src>0
    require(here.any(),'no eligible land')
    h=a['h'];before=h.copy()
    dist=nd.distance_transform_edt(~here)*.5
    safe=(p['e']&~here&~wet&~a['ambig'])
    inside=nd.binary_fill_holes(here|wet)
    close=(p['v'][:,:,0]>=2)&(dist<7.)
    fix=safe&(inside|close)
    if fix.any():
        guide=extend(h,here)
        for _ in range(12):
            smooth=nd.gaussian_filter(guide,.94)
            take=fix&(abs(smooth-guide)<.7);guide[take]=smooth[take]
        h[fix]=guide[fix];src[fix]=4
        a['cls'][fix]=extend(a['cls'],here)[fix]
    require(np.array_equal(before[here],h[here]),'old land moved')
    a['dtm']=extend(h,src>0);a['r']=np.where(p['good'],p['z']-a['dtm'],0)
    return int(fix.sum())
def build(q):
    key=q.key
    base=q.root/'base';out=q.root/'assembly'
    for b in [base,out]:
        b.mkdir(exist_ok=True)
        for k in ['grid.npz','plane.npz','water.npz','water.json','domain.json','evidence.json','semantic_votes.npz']:
            shutil.copyfile(q.out/k,b/k)
    b=scope(q,base)
    b.terrain.run(key);floor_test(q,base)
    b.ob.run(key)
    b.cars.run(key)
    original={kind:Counter(r['status'] for r in load(base/(kind+'.json'))) for kind in ('buildings','trees','vehicles')}
    save(base/'baseline.json',dict(counts=original,terrain=load(base/'land.json'),weights=sha(q.root/'semantic.json')))
    log('V5 operators',original)
    g=arrays(out/'grid.npz');p=arrays(out/'plane.npz');p,changes=lower_under_roofs(g,p)
    persist(out/'plane.npz',**p)
    cfg=load(out/'domain.json');cfg.update(plane=sha(out/'plane.npz'),roof_guard=changes);save(out/'domain.json',cfg)
    S=scope(q,out)
    S.terrain.run(key)
    land=floor_test(q,out);added=render_only_fill(land,p)
    persist(out/'land.npz',**land)
    floor_test(q,out)
    S.ob.run(key)
    shutil.copyfile(out/'buildings.json',out/'buildings.initial.json')
    S.ridge.build(key);S.facade.run(key)
    built=np.load(out/'built.npy')
    _,a,m=S.ob.data(key)
    trees=S.ob.trees(key,g,a,m,built)
    z=seat.corners(a)
    for t in trees:
        xy=np.array(t['center']);ij=tuple(np.floor(xy[::-1]*2).astype(int))
        if a['src'][ij]==0 or built[ij] or a['w'][ij]>0:
            t.update(status='candidate',review='unverified ground');continue
        height=float(seat.contact(z,xy[None])[0])
        if height<t['top']-.80:
            t.update(bottom=height,lower=np.clip(t['lower'],height+.08,t['top']-.5))
        else:t.update(status='candidate',review='conflicting ground height')
    save(out/'trees.json',trees)
    S.cars.run(key)
    if load(out/'vehicles.json'):
        S.align.run(key)
    before=land['h'].copy();folder=q.out;q.out=out
    try:materials(q,land,g)
    finally:q.out=folder
    require(np.array_equal(before,land['h'],equal_nan=True),'material changed height')
    floor_test(q,out)
    vehicles=load(out/'vehicles.json')
    if vehicles:
        shutil.copyfile(out/'vehicles.json',out/'vehicles.before.json')
        adjusted=S.transport.reseat(key,land,built)
        save(out/'vehicles.json',adjusted)
    buildings=load(out/'buildings.json')
    def summary():
        return {name:Counter(x['status'] for x in load(out/(name+'.json'))) for name in ['buildings','trees','vehicles']}
    save(out/'pre_mesh.json',dict(baseline=original,active=summary(),adjusted_ground_regions=changes,added_display=added))
    log('before solids',summary())
    return out
def geometry(q,out):
    a=floor_test(q,out);objects_list=[];meshes={};lost=[]
    raw=load(q.root/'geometry/extent.json')
    p0=q.work
    cells=np.load(p0/'index.npy',mmap_mode='r')
    heights=np.load(p0/'height.npy',mmap_mode='r')
    offset=np.load(p0/'offset.npy')
    cut=[cells[offset[i]:offset[i+1]] for i in range(len(q.names))]
    require(len(offset)==len(q.names)+1,'depth reference order')
    lib=P/'assets/vehicles';choice=load(lib/'library.json')['choices']
    from scipy.sparse import csr_matrix
    # Sparse frame support index; avoid a dense (#frames x #world_cells) allocation.
    ptr=csr_matrix((heights,cells,offset),shape=(len(q.names),q.size)).tocsc()
    for kind in ('buildings','trees','vehicles'):
        for rec in load(out/(kind+'.json')):
            key=rec['id'];obj=rec['cls'];ctr=np.array(rec['center']);rec['mesh']=key
            if obj=='vehicle':
                t=rec['template'];asset=lib/(t+'.npz');require(sha(asset)==choice[t]['sha256'],'wrong asset')
                rec.update(mesh=t,asset=sha(asset))
                if len(set(rec['frames']))<2:rec.update(status='candidate',review=['single witness'])
                objects_list.append(rec);continue
            if obj=='building':
                poly=sh.from_geojson(rec['polygon'])
                typ=rec.get('ridge')
                body=ridge.prism(poly,rec['bottom'],typ) if typ else mesh_v5p.level_mesh(poly,rec['top']-rec['bottom'])
                top=[]
                for w,h in rec['extras']:
                    cap=mesh_v5p.level_mesh(sh.from_geojson(w),h-rec['top']);cap.apply_translation([0,0,rec['top']-rec['bottom']]);top.append(cap)
                if top:body=trimesh.util.concatenate([body,*top])
                require(body.volume>0 and body.is_watertight and body.is_winding_consistent and body.area_faces.min()>1e-8,'bad building '+key)
                v=body.vertices.copy();v[:,:2]-=ctr;faces=body.faces.copy()
            else:
                v,faces,rec['vertex_groups']=mesh_v5p.crown(rec)
                phi=np.arange(12)*np.pi/6
                poly=sh.Polygon(ctr+np.stack([np.cos(phi),np.sin(phi)],1)*np.array(rec['radii'])[:,None])
            x0,y0,x1,y1=poly.bounds
            rr=np.mgrid[max(0,int(2*y0)):min(q.shape[0],int(2*y1)+1),max(0,int(2*x0)):min(q.shape[1],int(2*x1)+1)]
            ii,jj=rr.reshape(2,-1)
            mask=sh.contains_xy(poly,jj*.5+.25,ii*.5+.25)
            ids=ii[mask]*q.shape[1]+jj[mask]
            support=ptr[:,ids];good=(support.data>rec['bottom']+1)&(support.data<rec['top']+2)
            count=np.bincount(support.indices[good],minlength=len(q.names))
            refs=np.argsort(-count)[:12];rec['frames']=[q.names[i] for i in refs if count[i]>=3]
            rec['support_per_view']=[int(count[i]) for i in refs if count[i]>=3]
            if len(rec['frames'])<2:
                lost.append(key);rec.update(status='candidate',review='depth witnesses insufficient')
            meshes[key+'v']=np.float32(v);meshes[key+'f']=np.int32(faces)
            objects_list.append(rec)
    require(len(set(r['id'] for r in objects_list))==len(objects_list),'duplicate objects')
    for item in objects_list:require(set(item['frames'])<=set(q.names),'foreign image reference')
    persist(out/'solids.npz',**meshes)
    save(out/'inventory.json',objects_list)
    cnt=Counter(x['cls'] for x in objects_list if x['status']!='candidate')
    counts=dict(whole={k:sum(t['cls']==k for t in objects_list) for k in ['building','vehicle','tree']},
                visible={k:cnt[k] for k in ['building','vehicle','tree']},weak=lost,
                mesh_sha=sha(out/'solids.npz'),inventory=sha(out/'inventory.json'),height=sha(out/'land.npz'))
    save(out/'coarse.json',counts);log('visible',counts['visible'])
    return objects_list
if __name__=='__main__':
    root=path_for(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'first')
    with exclusive(root,'objects'):
        q=Scene(root,check=False)
        out=build(q);geometry(q,out)
