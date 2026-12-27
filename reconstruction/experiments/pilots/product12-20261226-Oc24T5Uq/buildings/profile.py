"""Stage 2. Fit repeatable cylindrical vaults or planar fields and retain a common roof/wall boundary."""
from ground import *
from scipy.optimize import least_squares
import ast
def build_legacy_scope():
    spaces=dict(np=np,sh=sh,need=need)
    for filename,names in [('meshcraft.py',{'weld','Shell','edges','wall_loop'}),('plane_mesh.py',{'join_perimeter'})]:
        root=L/'src'/filename
        nodes=[q for q in ast.parse(root.read_text()).body if isinstance(q,(ast.FunctionDef,ast.ClassDef))and q.name in names]
        need(len(nodes)==len(names),'legacy AST')
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(root),'exec'),spaces)
    return spaces
LEG=build_legacy_scope()
def archive_parts(folder,archive='geometry'):
    with np.load(folder/(archive+'.npz'))as z:
        vv=[]
        for key in ('wall','roof'):
            v=z[key+'_v'].astype(float);f=z[key+'_f'].astype('i4')
            tags=z[key+'_tag']if key+'_tag'in z else z[key+'_id']if key+'_id'in z else np.full(len(f),-1,'i4')
            vv.append((v,f,tags))
    return vv
def join_pieces(vf):
    v,f=parts(vf);w,inv=np.unique(v,axis=0,return_inverse=True);g=inv.reshape(-1)[f].astype('i4')
    need((edges(g)[2]==2).all(),'welded perimeter')
    return compact(w,g)
def fit_repeat(R,x):
    rot=np.asarray(R['T']['R']);lo=np.asarray(R['T']['lo'])
    S,T=(x[:,:2]@rot-lo).T
    W,H=R['T']['extent']
    valley=np.array(R['troughs']);dist=float(np.median(np.diff(valley)));half=dist/2
    need(len(valley)>2 and np.ptp(np.diff(valley))<.02*dist,'support periodicity')
    t0=valley[0];t1=valley[-1];d=np.mod(T-t0,dist)-half
    inside=(S>1.2)&(S<W-1.2)&(T>t0)&(T<t1)
    need(inside.sum()>80,'insufficient points')
    s=S-W*.5
    def z(q,d,s):
        h,grade,r=q
        return h+grade*s+np.sqrt(1+grade*grade)*(np.sqrt(np.maximum(0.,r*r-d*d))-r)
    u=x[inside,2];a=d[inside];b=s[inside]
    sel=np.linspace(0,len(u)-1,min(len(u),10000)).astype(int)
    fit=least_squares(lambda q:z(q,a[sel],b[sel])-u[sel],[np.median(u)+.2,0.,dist],bounds=([-np.inf,-.4,1.01*half],[np.inf,.4,50.*dist]),loss='soft_l1',f_scale=.08)
    h,k,r=fit.x;arc=np.arcsin(half/r)
    n=max(8,int(np.ceil(arc/np.arccos(1-.0008/r))))
    if n%2:n+=1
    starts=np.empty(0);endpoints=[]
    for j,t in enumerate(valley[:-1]):
        angles=np.linspace(-arc,arc,n+1)
        xx=half+r*np.sin(angles);xx[0]=0.;xx[-1]=dist
        starts=np.r_[starts,t+xx[:-1]]
    starts=np.r_[starts,t1]
    y=z(fit.x,np.mod(starts-t0,dist)-half,0.)
    fringe=[]
    for direction,edge,width in [(-1,t0,t0),(1,t1,H-t1)]:
        distance=direction*(T-edge)
        reg=(distance>=min(width*.55,1.5))&(distance<width-.30)&(S>1.)&(S<W-1.)
        q0=float(np.median((x[:,2]-s*k)[reg])) if reg.sum()>=20 else h
        u0=edge+direction*min(1.55,width*.6)
        if width>.35:
            starts=np.r_[starts,u0];y=np.r_[y,q0]
        fringe.append(dict(t=u0,z=q0,n=int(reg.sum()),support='robust offset'if reg.sum()>=20 else 'raised to crest'))
    ix=starts.argsort();starts=starts[ix];y=y[ix]
    err=abs(z(fit.x,a,b)-u)
    spec=dict(origin=lo.tolist(),rotation=rot.tolist(),width=W,run=H,period=dist,valleys=valley,
        sagitta_limit=r*(1-np.cos(arc/n)),radius=r,grade_axis=k,height_at_mid=h,n_facets_per_bay=n,
        n=len(u),modeling_med=np.median(err),modeling_p90=np.quantile(err,.9),fringe=fringe,stations=starts,profile=y)
    def hs(X):
        a,b=(X[:,:2]@rot-lo).T
        return np.interp(b,starts,y)+k*(a-W*.5)
    return spec,hs
def arc_roof(folder):
    case=load(folder/'case.json');R=load(folder/'fit.json')
    with np.load(folder/'samples.npz')as zz:x=zz['U'].astype(float)
    spec,h=fit_repeat(R,x)
    # All cap panels follow one transverse chord template, including the two end flats.
    P0=sh.orient_polygons(sh.from_geojson(case['roof']))
    W0=sh.orient_polygons(sh.from_geojson(case['wall']))
    v,f,_=archive_parts(folder)[0];ring=LEG['wall_loop'](v,f)
    w=sh.Polygon(v[ring,:2]);need(sh.equals_exact(w,W0,1e-4,normalize=True)or w.symmetric_difference(W0).area<.001,'wall XY')
    z0=v[ring,2]
    need(np.ptp(z0)<1e-6 and P0.is_valid and W0.is_valid,'eave datum')
    cuts=[]
    for t0 in spec['stations']:
        a=np.array([[-5.,t0],[spec['width']+5,t0]])
        cuts.append(sh.LineString((a+spec['origin'])@np.array(spec['rotation']).T))
    graph=sh.node(sh.MultiLineString([P0.exterior]+cuts))
    cells=[p for p in sh.get_parts(sh.polygonize(sh.get_parts(graph)))if P0.contains(p.representative_point())]
    need(abs(sum(p.area for p in cells)-P0.area)<.0001,'all roof covered')
    s=LEG['Shell']()
    for i,p in enumerate(cells):s.face(p,h,10+i)
    top=s.make()[0];datum=min(z0[0],float(top[:,2].min())-.12)
    if datum<z0[0]:
        need(v[np.setdiff1d(np.arange(len(v)),ring),2].max()<datum-.01,'wall clearance')
        v[ring,2]=np.float32(datum)
    LEG['join_perimeter'](s,P0,W0,float(v[ring[0],2]))
    rv,rf,tag=s.make()
    joined=join_pieces([(v,f),(rv,rf)])
    return joined,dict(spec,kind='repeat-cylinder',roof_cells=len(cells),wall_eave=float(v[ring[0],2]))
def candidate(source,mode,t,evidence='inferred'):
    site,oid=source['site'],source['oid']
    d=SIX/site/'objects'/oid
    if mode=='cylinder':
        (v,f),spec=arc_roof(d)
    else:
        parts0=archive_parts(d,mode);(v,f)=join_pieces([(vv,ff)for vv,ff,tag in parts0])
        spec=dict(geometry=mode,kind=load(d/'fit.json')['kind'])
    out=improved(source,v,f,spec,t,evidence)
    return out
def improved(source,v,f,spec,t,evidence='inferred'):
    q=check(v,f);s=check(f32(v),f);need(q['ok']and s['ok'],('weld',q,s))
    generated=dict(source=str(SIX/source['site']/'objects'/source['oid']),source_key=source['oid'],subtype='building',quality=q,quality_float32=s,fit=spec,
        method=spec['kind'],scope='development profile only, awaiting gates',material_basis='default uncalibrated concrete proxy')
    ids,names,counts=regular_groups(v,f);generated.update(group_names=names,group_counts=counts)
    q0=dict(site=source['site'],kind='building',oid=source['oid'],v=v,f=f,groups=ids,meta=generated,mat='concrete',evidence=evidence)
    z,e=lower(q0,t)
    need(not e['state'].startswith('unsafe'),'ground closure')
    return z
if __name__=='__main__':
    for site in SITES:
        dest=M/'preview';terrain=Terrain(site,P/'terrain/candidate/out')
        for p0 in sorted((SIX/site/'objects').glob('*/fit.json')):
            k=load(p0)['kind'];scope=load(p0.parent/'case.json')
            if k not in ('parallel','gable','hip'):continue
            p=M/'fitted2/base'/site/(p0.parent.name+'.npz')
            if not p.exists():continue
            if k!='parallel'and len(list((dest/site).glob('*.npz')))>=8:continue
            try:
                s=candidate(read(p),'cylinder'if k=='parallel'else 'geometry',terrain)
                path=emit(dest,s);meta=s['meta'];fit=meta['fit']
                print(path,fit['kind'],len(s['f']),meta['group_counts'],fit.get('modeling_p90'))
            except Exception as x: print('failed',p,repr(x))
