"""Analytic re-roofing from supported plate heights and structured measured profiles."""
from domains import *
from vault import controlled
from caps import parapet_panels
from constrained import refit,relief
from profile import arc_roof,LEG,archive_parts,join_pieces,improved,fit_repeat
from scipy.optimize import least_squares
def extrude_top(v,f,zbottom):
    # A true roof graph has no overlapping projected cells. Preserve every outer eave node.
    n=normal(v,f);up=n[:,2]>.12*np.linalg.norm(n,axis=1)
    vv,ff=compact(v,f[up]);rim=LEG['edges'](ff)
    need(len(rim)>2 and len(np.unique(rim))==len(rim),'open upper profile')
    p=vv.copy();p[:,2]=zbottom;need((vv[:,2]>zbottom+.01).all(),'lower cap')
    a,b=rim.T;m=len(p)
    g=np.vstack([ff,ff[:,::-1]+m,np.c_[b,a,a+m],np.c_[b,a+m,b+m]])
    return np.vstack([vv,p]),g.astype('i4')
def arc_analytic(d,caps=False):
    r=load(d/'fit.json');j=load(d/'case.json')
    with np.load(d/'samples.npz')as u:spec,h=controlled(r,u['U'].astype(float))
    # Conform the eave to the measured wall notch, avoiding the old floating exterior seam.
    hull=sh.orient_polygons(sh.from_geojson(j['wall']))
    canopy=sh.from_geojson(j['roof'])
    spec.update(kind='repeat-cylinder',eave_projection_change_m2=hull.symmetric_difference(canopy).area)
    need(hull.geom_type=='Polygon' and spec['eave_projection_change_m2']<.005*hull.area,'off-axis eave')
    lines=[hull.exterior]
    for b in spec['stations']:
        xy=np.array([[-5.,b],[spec['width']+5.,b]])
        lines.append(sh.LineString((xy+spec['origin'])@np.asarray(spec['rotation']).T))
    graph=sh.node(sh.MultiLineString(lines));S=LEG['Shell']()
    cells=[p for p in sh.get_parts(sh.polygonize(sh.get_parts(graph)))if hull.contains(p.representative_point())]
    need(abs(sum(p.area for p in cells)-hull.area)<.001,'whole cylinder')
    for i,p in enumerate(cells):S.face(p,h,i+1)
    if caps:v,f,tag=parapet_panels(r,hull,spec,h)
    else:v,f,tag=S.make()
    zbase=archive_parts(d)[0][0][:,2].min()
    v,f=extrude_top(v,f,zbase)
    spec.update(roof_cells=len(cells),foundation_floor=float(zbase))
    return (v,f),spec
def projection(v,f):
    return sh.union_all(sh.polygons(v[f,:2]))
def modes(c):
    q=c['q'];d=SIX/q['site']/'objects'/q['oid'];out=['plates','shared','relief']
    if (d/'fit.json').is_file():
        kind=load(d/'fit.json')['kind']
        if kind=='parallel':out=['cylinder_full','cylinder_light','cylinder']
        else:
            out.append('geometry')
            if(d/'proposal.npz').exists():out.append('proposal')
            if(d/'terrace_trial/full.json').exists():out.append('terrace')
    return out
def robust_offset(y):
    need(len(y),'no heights')
    # Half-overlapped histogram, fixed 20 cm modal band.
    q=np.rint(10*y).astype('i')
    k,n=np.unique(q,return_counts=True)
    b=np.bincount(q-k.min(),minlength=1)
    z=(k.min()+np.argmax(np.convolve(b,[1.,2.,1.],'full'))-1)*.1
    a=abs(y-z)<.20
    return float(np.median(y[a])),a
def shell_panel(p,h,base):
    # Uniform extrusion with planar upper surface and optional cutouts.
    xy=np.asarray(p.exterior.coords[:-1]);need(not len(p.interiors),'simple extrusion')
    z=h(xy);need(np.min(z)>base+.03,'nonpositive block')
    upper=np.c_[xy,z];under=np.c_[xy,np.full(len(xy),base)]
    S=LEG['Shell']();S.face(p,h,1);S.face(p,lambda x:np.full(len(x),base),2,True)
    for i in range(len(xy)):S.panel(upper[i],upper[i-1],under[i-1],under[i],3)
    v,f,_=S.make();a=solid(v,f)
    need(a.status()==mf.Error.NoError and a.volume()>0,'extrusion')
    return a
def arch_lights(d,v,f,spec):
    r=load(d/'fit.json')
    with np.load(d/'samples.npz')as o:x=o['U'].astype(float)
    R=np.array(spec['rotation']);lo=np.array(spec['origin']);W=spec['width'];k=spec['grade_axis']
    a,b=(x[:,:2]@R-lo).T;z=x[:,2]-k*(a-.5*W)
    items=[];prisms=[]
    for p in r['parts']:
        x0,x1=p['x'];y0,y1=p['y'];mode=p['kind']
        inside=(a>x0+.15)&(a<x1-.15)&(b>y0+.06)&(b<y1-.06)
        row=dict(kind=mode,x=[x0,x1],y=[y0,y1],n=int(inside.sum()),source='training support proposal',kept=False)
        items.append(row)
        if inside.sum()<30:row['reason']='sparse';continue
        t=b[inside]-y0;u=z[inside];host=lambda y:np.interp(y,spec['stations'],spec['profile'])
        dz=u-host(t+y0)
        if np.median(dz)<.10 or (dz>.06).mean()<.60:row['reason']='weak relief';continue
        fit=least_squares(lambda h:h[0]+t*h[1]-u,[np.median(u),0.],loss='soft_l1',f_scale=.06)
        h,slope=fit.x
        residual=abs(h+t*slope-u)
        if np.median(residual)>.18 or abs(slope)>.9:row['reason']='no stable cover plane';continue
        hinge=0.;hinge_pitch=0.;far=y1
        # The raised light has a rising and a flatter visor; terminate it at the last supported bin
        # before the observed return toward the host roof.
        if mode=='monitor':
            ends=np.linspace(0,y1-y0,max(7,round((y1-y0)/.12)))
            med=np.array([np.median(u[(t>=j)&(t<l)])if np.sum((t>=j)&(t<l))>3 else -np.inf for j,l in zip(ends,ends[1:])])
            peak=int(np.argmax(med))
            if peak>=len(med)//2:
                last=np.flatnonzero(med>=med[peak]-.085)[-1]
                far=y0+ends[last+1]
            front=t<=far-y0
            def err(p):
                a0,a1,a2,y=p
                return a0+a1*t[front]+a2*np.maximum(0,t[front]-y)-u[front]
            cut=y1-y0
            zm=least_squares(err,[h,.8,-.6,.48*cut],bounds=([-np.inf,.3,-1.25,.24*cut],[np.inf,1.4,0.,.75*cut]),loss='soft_l1',f_scale=.035)
            if len(zm.fun)>32 and np.median(abs(zm.fun))<np.median(residual)*.9:
                h,slope,hinge_pitch,hinge=zm.x;residual=abs(zm.fun)
        def top(y):
            return h+slope*(y-y0)+hinge_pitch*np.maximum(0.,y-y0-hinge)
        cuts=np.r_[y0,np.array(spec['stations'])[(np.array(spec['stations'])>y0)&(np.array(spec['stations'])<far)],far]
        if hinge>0:cuts=np.sort(np.r_[cuts,y0+hinge])
        g=top(cuts)-host(cuts)
        if g.min()<.012:
            # Terminate at the measured intersection instead of lifting the whole panel.
            clear=np.flatnonzero(g>.012)
            if not len(clear) or np.ptp(clear)+1!=len(clear):row['reason']='buried cover';continue
            i,j=clear[[0,-1]]
            if i>0:
                t0=cuts[i-1]+(cuts[i]-cuts[i-1])*(.012-g[i-1])/(g[i]-g[i-1])
            else:t0=y0
            if j+1<len(g):
                t1=cuts[j]+(cuts[j+1]-cuts[j])*(.012-g[j])/(g[j+1]-g[j])
            else:t1=far
            if t1-t0<.50*(y1-y0):row['reason']='too narrow';continue
        else:t0,t1=y0,far
        polygon=sh.orient_polygons(sh.Polygon((np.array([[x0,t0],[x1,t0],[x1,t1],[x0,t1]])+lo)@R.T))
        def ht(xy):
            s,t=(xy@R-lo).T
            return top(t)+k*(s-.5*W)
        base=min(host(cuts))+min(k*(x0-.5*W),k*(x1-.5*W))-.10
        if hinge and t0+.03<y0+hinge<t1-.03:
            S=LEG['Shell']()
            for j,(r1,r2)in enumerate([(t0,y0+hinge),(y0+hinge,t1)]):
                rs=np.array([[x0,r1],[x1,r1],[x1,r2],[x0,r2]])
                S.face(sh.orient_polygons(sh.Polygon((rs+lo)@R.T)),ht,j)
            w,g,_=S.make();prism=solid(*extrude_top(w,g,base))
        else:prism=shell_panel(polygon,ht,base)
        row.update(kept=True,t=[t0,t1],pitch=slope,change=hinge_pitch,hinge=hinge,height_at_y0=h,host_median_offset_m=np.median(dz),
                   median_abs_error=np.median(residual),p90_abs_error=np.quantile(residual,.9))
        prisms.append(prism)
    need(prisms,'no supported light')
    a=mf.Manifold.batch_boolean([solid(v,f)]+prisms,mf.OpType.Add)
    need(a.status()==mf.Error.NoError,'vault union')
    w,g=mesh(a.simplify(.00012))
    return w,g,dict(spec,lights=items,n_lights=len(prisms),kind='repeat-cylinder-with-lights',merge_tolerance_m=.00012)
def terrace(d):
    # Keep the measured single lower step, replace the old free-form high surface by its fitted plane.
    root=d/'terrace_trial';v,f,t=archive_parts(root)[0]
    ring=LEG['wall_loop'](v,f);p=sh.orient_polygons(sh.Polygon(v[ring,:2]));datum=v[ring[0],2]
    a=load(root/'full.json')['shape'];top=a['upper'];need(top['kind']=='deck' and len(top['planes'])==1,'single upper plane')
    lo=sh.orient_polygons(sh.from_geojson(a['partition']));hi=sh.orient_polygons(p.difference(lo))
    need(hi.geom_type=='Polygon' and lo.difference(p).area<1.e-6,'step partition')
    off=float(a['lower']);coef=np.array(top['planes'][0])
    S=LEG['Shell']();S.face(hi,lambda x:x@coef[:2]+coef[2],10)
    LEG['join_perimeter'](S,hi,hi,off)
    S.face(lo,lambda x:np.full(len(x),off),50)
    LEG['join_perimeter'](S,p,p,float(datum))
    w,g,tag=S.make();v,f=join_pieces([(v,f),(w,g)])
    return v,f,dict(kind='terrace',upper_plane=coef,step_z=off,low_xy=sh.to_geojson(lo),source=str(root/'full.json'))
def profile(c,mode):
    q=c['q'];d=SIX/q['site']/'objects'/q['oid'];root=d/'fit.json';cfg=load(root)
    if mode=='terrace':v,f,spec=terrace(d)
    elif mode.startswith('cylinder'):
        (v,f),spec=arc_analytic(d,mode=='cylinder_full')
        if mode!='cylinder':v,f,spec=arch_lights(d,v,f,spec)
    else:
        chunks=archive_parts(d,mode);v,f=join_pieces([(v,f)for v,f,tags in chunks])
        spec=dict(kind=cfg['kind'],geometry=mode,model_file=str(d/(mode+'.npz')),
                  input_tags=[np.unique(tags).tolist()for v,f,tags in chunks],parametric_source=str(root))
        # Do not do independent per-triangle testing of a surface called one plane upstream.
        orig=[]
        for w,g,tags in chunks[1:]:
            n=normal(w,g);k=n[:,2]>.12*np.linalg.norm(n,axis=1)
            for tag in np.unique(tags[k]):
                ff=g[k&(tags==tag)];X=w[np.unique(ff)]
                uu=X-X.mean(0);h=np.linalg.svd(uu,full_matrices=False)[2][-1]
                dev=abs(uu@h).max()
                orig.append(dict(tag=int(tag),n=len(ff),deviation_m=dev))
        spec['source_planes']=orig
    if any(x['role']=='post'for x in q['meta']['parts']):
        original=read(M/os.environ['P12_LOWER']/'base'/q['site']/(q['oid']+'.npz'))if os.environ.get('P12_LOWER')else q
        sub=split(original['v'],original['f']);i=max(range(len(sub)),key=lambda j:sub[j][0][:,2].max());top=sub.pop(i)
        level=float(top[0][:,2].min())
        need(len(sub)>=2 and max(w[:,2].max()for w,g in sub)<level,'supported level')
        rv,rf,_=chunks[1];upper=extrude_top(rv,rf,level)
        v,f=parts(sub+[upper])
        spec.update(frozen_lower_components=len(sub),retain_below_m=level)
    x=improved(q,v,f,spec,c['t']);return x
def plates(c):
    q=c['q'];f=q['f'];v=q['v'];y=v.copy();G=q['groups'];X=c['X'];h=c['h'];face=c['face'];m=c['masks']['roof']
    n=normal(v,f);mask=n[:,2]>.965*np.linalg.norm(n,axis=1);members=G[face]
    tags=np.unique(G[mask]);changes=[];moves=defaultdict(list);locks=set()
    # Shared top edges stay shared. A lower patch is never extended across another roof.
    for gid in tags:
        ff=f[G==gid];a=.5*n[G==gid,2].sum();z=np.unique(ff);vals=v[z,2]
        if a<3. or np.ptp(vals)>.03:locks.update(z);continue
        inside=(members==gid)&m&(abs(X[:,2]-h)<3.5)
        ix=np.flatnonzero(inside)
        if len(ix)<18:locks.update(z);continue
        delta=X[ix,2]-h[ix];dz,ok=robust_offset(delta)
        if ok.sum()<max(14,.38*len(ix)) or abs(dz)<.012:locks.update(z);continue
        xx=X[ix[ok],:2];foot=sh.convex_hull(sh.multipoints(xx))
        if foot.area<.12*a:locks.update(z);continue
        xy0=xx.mean(0);slope=np.zeros(2)
        if ok.sum()>=48 and foot.area>.40*a:
            A=np.c_[xx-xy0,np.ones(ok.sum())]
            p=least_squares(lambda p:A@p-delta[ok],[0.,0.,dz],loss='soft_l1',f_scale=.04).x
            if np.linalg.norm(p[:2])<.12 and np.median(abs(A@p-delta[ok]))<.75*np.median(abs(delta[ok]-dz)):
                slope=p[:2];dz=p[2]
        d=dz+(v[z,:2]-xy0)@slope
        tag=len(changes)
        changes.append(dict(id=int(gid),dz=dz,slope=slope,origin_xy=xy0,area=a,points=len(ix),support=int(ok.sum()),hull=foot.area))
        for u,t in zip(z,d):moves[u].append((t,tag))
    # Incompatible shifts at a shared vertex cannot be projected independently.
    by_gid={ch['id']:i for i,ch in enumerate(changes)}
    for gid in np.unique(G[n[:,2]>.12*np.linalg.norm(n,axis=1)]):
        if gid not in by_gid:locks.update(np.unique(f[G==gid]))
    stop=set()
    for u,items in moves.items():
        if u in locks or np.ptp([x[0] for x in items])>.0001:stop.update(i for d,i in items)
    while True:
        old=len(stop)
        for items in moves.values():
            indices={i for d,i in items}
            if indices.intersection(stop):stop.update(indices)
        if old==len(stop):break
    for u,items in moves.items():
        if items[0][1]not in stop:y[u,2]+=np.mean([x[0]for x in items])
    valid=[x for i,x in enumerate(changes)if i not in stop];need(valid,'no supported independent plate adjustment')
    spec=dict(kind='measured_plate_levels',levels=valid,blocked=len(stop),base_identity=True)
    return improved(q,y,f,spec,c['t'])
def build(c,mode):
    q=c['q'];generator={'shared':refit,'relief':relief,'plates':plates}.get(mode);x=generator(c) if generator else profile(c,mode)
    meta=x['meta'];spec=meta['fit']
    meta.update(source=str(BASE/q['site']/(q['oid']+'.npz')),source_sha=sha(BASE/q['site']/(q['oid']+'.npz')),source_p1=q['meta']['source'],
           source_parts=q['meta']['parts'],method=mode,profile_family=spec['kind'],observation_sha=c['description']['fixed_samples']['sha'])
    return x
if __name__=='__main__':
    for pair in sys.argv[1:]:
        site,k=pair.split('/');t=Terrain(site);q=read(BASE/site/(k+'.npz'));c=fixed(q,t,cache(site))
        print(site,k,c['description']['n_groups'],c['description']['noise_m'])
        for mode in modes(c):
            try:
                x=build(c,mode);sp=x['meta']['fit'];print(mode,len(x['f']),sp['kind'],sp.get('n_lights'),x['meta']['group_counts'],sp.get('source_planes',[])[:2])
            except Exception as e:print(mode,'no',repr(e)[:650])
