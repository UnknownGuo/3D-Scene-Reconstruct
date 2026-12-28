"""Local training-only coverage experiment. Heading and neighbouring cameras restrict proposals,
never the final incremental geometric solve or its validation. No recovered information feeds back.
"""
from gap_survey import *
from reference_audit import sec
from diagnose_gaps import graph
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from contextlib import closing
def compiler():
    src=X/'profile_match.c'
    (X/'native').mkdir(exist_ok=True)
    name=X/'native'/('corridor-'+sha(src)[:18]+'.so')
    if not name.exists():
        t=name.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['cc','-std=c11','-Wall','-Werror','-O3','-march=native','-shared','-fPIC',src,'-lm','-o',t],check=True)
        t.replace(name)
    lib=ct.CDLL(str(name));fn=lib.corridor
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*4+[ct.c_float]*4+[ct.c_void_p];fn.restype=ct.c_int
    return fn
def wrap(d):return (d+180)%360-180
def heading(R):return -np.degrees(np.arctan2(R[0,1],R[0,0]))
def xyz(r):return np.array([r[k] for k in ['x','y','z']],float)
def predicted(t,rows,reg):
    require(t['gimbal_pitch']<-78 and t['rel_alt']>28,'only high, near-nadir views are eligible')
    when=sec(t.get('dt'))
    require(when is not None,'no camera clock')
    seq=[r for n,r in rows.items() if n in reg and r['camera']==t['camera'] and r.get('gimbal_pitch')!=None and abs(r['gimbal_pitch']-t['gimbal_pitch'])<=5 and sec(r.get('dt'))!=None and 'x' in r and abs(sec(r['dt'])-when)<65]
    seq.sort(key=lambda r:abs(sec(r['dt'])-when));seq=seq[:12]
    require(len(seq)>=4,'insufficient time neighbours')
    offsets=np.array([reg[r['name']].projection_center()-xyz(r) for r in seq])
    shift=np.median(offsets,0);sigma=np.median(np.linalg.norm(offsets-shift,axis=1))
    require(sigma<2.5 and np.linalg.norm(shift)<25,'position uncertainty')
    R=[reg[r['name']].cam_from_world().rotation.matrix() for r in seq]
    yaws=np.array([heading(M) for M in R])
    opts=[]
    for k in ['gimbal_yaw','flight_yaw']:
        if any(r.get(k) is None for r in seq+[t]):continue
        d=wrap(yaws-np.array([r[k]for r in seq]))
        base=wrap(d[0]+np.median(wrap(d-d[0])))
        opts.append((np.median(abs(wrap(d-base))),k,base))
    require(opts,'missing azimuth')
    spread,k,angle=min(opts)
    require(spread<6,'heading uncertainty')
    yaw=wrap(t[k]+angle)
    rotations=[v@Rotation.from_euler('z',yaw-a,degrees=True).as_matrix() for v,a in zip(R,yaws)]
    M=Rotation.from_matrix(np.stack(rotations)).mean().as_matrix()
    return xyz(t)+shift,M,dict(neighbours=[r['name'] for r in seq],angle=yaw,mode=k,yaw_mad=spread,position_mad=sigma)
def pack(kp,camera,C,R,descriptors):
    require(kp.shape==(len(descriptors),6) and descriptors.shape[1]==128 and descriptors.dtype==np.uint8,'SIFT type')
    M=camera.cam_from_img(kp[:,:2].astype(float))
    rays=np.c_[M,np.ones(len(M))]@R
    require(rays[:,2].max()<-.15 and C[2]>18,'invalid active view')
    ray=-rays[:,:2]/rays[:,2,None]
    pos=C[:2]+C[2]*ray
    scale=np.log(np.maximum(np.hypot(kp[:,2],kp[:,4]),.1)*C[2]/camera.focal_length)
    direction=(np.arctan2(kp[:,4],kp[:,2])+np.radians(heading(R)))%(2*np.pi)
    points=np.ascontiguousarray(np.c_[pos,direction,scale],dtype='f4')
    require(np.isfinite(points).all() and (abs(points[:,:2])<10000).all(),'bad bounds')
    return (points,ray,C,np.ascontiguousarray(descriptors),kp[:,:2].astype(float))
def match(pack1,pack2,func,params):
    P,ray,A,d1,pt1=pack1;Q,_,B,d2,pt2=pack2
    def at(z):
        return B[:2]+(A[:2]+(A[2]-z)*ray-B[:2])*(B[2]/(B[2]-z))
    lo=at(-.24*min(A[2],B[2]))
    hi=at(.535*min(A[2],B[2]))
    data=np.ascontiguousarray(np.c_[lo,hi,P[:,2:]],dtype='f4')
    require(np.isfinite(data).all() and abs(data).max()<100000,'bad approximation')
    out=np.empty((len(P),2),np.int32)
    width,angle,ratio,dist=params
    require(np.isfinite(params).all() and .2<=width<=20 and 0<angle<180 and 0<ratio<1 and 0<dist<2,'invalid matcher settings')
    for xy,desc in [(data,d1),(Q,d2)]:
        require(0<len(xy)<=60000 and xy.dtype==np.float32 and xy.flags.c_contiguous and np.isfinite(xy).all() and abs(xy).max()<100000 and xy.shape==(len(xy),6 if xy is data else 4),'matcher point shape')
        require(desc.shape==(len(xy),128) and desc.dtype==np.uint8 and desc.flags.c_contiguous,'matcher descriptor shape')
    n=func(len(P),len(Q),data.ctypes.data,Q.ctypes.data,d1.ctypes.data,d2.ctypes.data,float(width),float(np.radians(angle)),float(ratio),float(dist),out.ctypes.data)
    require(0<=n<=min(len(P),len(Q)),'corridor search error')
    return out[:n].astype('u4')
def solve(folder,db,global_refs,case):
    sparse=folder/'sparse';sparse.mkdir(exist_ok=True)
    opts=pc.IncrementalPipelineOptions();opts.num_threads=6;opts.random_seed=73;opts.mapper.random_seed=73;opts.triangulation.random_seed=73
    opts.ba_refine_focal_length=False;opts.ba_refine_principal_point=False;opts.ba_refine_extra_params=False
    maps=pc.incremental_mapping(db,folder/'photos',sparse,opts);records={}
    for k,m in maps.items():
        camera=global_refs[case['references'][0]].camera
        require(all(np.allclose(v.params,camera.params,atol=.0001) for v in m.cameras.values()),'intrinsics changed')
        records[str(k)]=compare_global(global_refs,m,case['targets'],case['references'])
    return records
def local_pass(path,source,dest,refs,rows,case,params):
    todo=case['targets'];train=case['references']
    dest.mkdir(exist_ok=True)
    if not (dest/'photos').exists():(dest/'photos').symlink_to(source/'photos')
    imgs=dest/'photos'
    require(imgs.resolve()==(source/'photos').resolve() and set(p.name for p in imgs.iterdir())==set(todo+train),'local list')
    camera=refs[train[0]].camera;tab=source/'features.db';target=dest/'features.db'
    for n in todo+train:require(n in rows and rows[n]['sha256']==sha(imgs/n),'training data only')
    if not (dest/'verified.json').exists():
        require(not target.exists(),'results changed. select a new run')
        coords={};desc={};priors={}
        with closing(sqlite3.connect('file:'+str(tab)+'?mode=ro&immutable=1',uri=True)) as c,closing(sqlite3.connect(target)) as out:
            c.backup(out)
            ids={i:n for i,n in c.execute('select image_id,name from images')}
            require(set(ids.values())==set(todo+train),'unknown views')
            for i,n in ids.items():
                k,l,d=c.execute('select rows,cols,data from keypoints where image_id=?',(i,)).fetchone()
                xy=np.frombuffer(d,'f4').reshape(k,l)
                d=np.frombuffer(c.execute('select data from descriptors where image_id=?',(i,)).fetchone()[0],np.uint8).reshape(k,128)
                if n in refs:
                    C=refs[n].projection_center();R=refs[n].cam_from_world().rotation.matrix()
                else:
                    C,R,meta=predicted(rows[n],rows,refs)
                    priors[n]=dict(C=C,R=R,**meta)
                coords[i]=pack(xy,camera,C,R,d)
        save(dest/'priors.json',priors)
        workers=compiler()
        jobs=[(i,j) for i,n in sorted(ids.items()) for j,m in sorted(ids.items()) if i<j and (n in todo or m in todo)]
        require(target.resolve()!=tab.resolve(),'isolate feature trial')
        def compute(pair):
            i,j=pair
            return pair,match(coords[i],coords[j],workers,params)
        with closing(sqlite3.connect(target)) as b:
            # Edit only a new, private copy. Preserve all anchor-to-anchor input correspondences.
            for i,j in jobs:
                for table in ['matches','two_view_geometries']:b.execute('delete from '+table+' where pair_id=?',(pc.image_pair_to_pair_id(i,j),))
            b.commit()
        test=pc.Database.open(target)
        counts=[];links=[]
        with ThreadPoolExecutor(6) as threads:
            for order,((i,j),m) in enumerate(threads.map(compute,jobs),1):
                test.write_matches(i,j,m);counts.append(len(m))
                links.append(ids[i]+' '+ids[j])
                if order%40==0:log('corridor matches',order,len(jobs),stats(counts))
        test.close()
        note=dest/'pairs.txt';note.write_text(''.join(q+'\n' for q in links))
        pc.verify_matches(target,note,options=pc.TwoViewGeometryOptions())
        require(not Path(str(target)+'-wal').exists() or Path(str(target)+'-wal').stat().st_size==0,'pending transactions')
        with closing(sqlite3.connect('file:'+str(target)+'?mode=ro&immutable=1',uri=True)) as db:
            require(db.execute('PRAGMA quick_check').fetchall()==[('ok',)],'verification store')
            V=graph(db,todo,refs)
            n,N=db.execute('select count(*),sum(case when rows>=15 then 1 else 0 end) from two_view_geometries').fetchone()
        save(dest/'verified.json',dict(bridge=V,pairs=n,usable=N,tested=len(jobs),matches=stats(counts)))
        log('verified',n,N,sum(r['model_links'] for r in V.values()))
    if not (dest/'models.json').exists():save(dest/'models.json',solve(dest,target,refs,case))
    return load(dest/'models.json')
def check(path,origin,variant,params):
    work=path/'local_recovery'
    require(re.fullmatch('[A-Za-z0-9_-]+',origin) and re.fullmatch('[A-Za-z0-9_-]+',variant) and variant!=origin,'independent version')
    spec=load(work/origin/'plan.json');src=load(path/'source.json');m=load(path/'models.json')
    require(src['digest']==spec['source']==fingerprint(src['files']) and spec['aligned']==sha(path/'alignment.json'),'primary drift')
    seq={t['name']:t for t in src['files'] if t['role']=='model'}
    master=pc.Reconstruction(path/'metric');refs={master.images[i].name:master.images[i] for i in master.reg_image_ids()}
    require(set(seq)-set(m['missing'])==set(refs),'unregistered list')
    folder=work/variant;folder.mkdir(exist_ok=True)
    data=dict(params=params,program=sha(__file__),matcher=sha(X/'profile_match.c'),source=sha(work/origin/'plan.json'),protocol=sha(X/'COVERAGE.md'))
    if (folder/'input.json').exists():require(load(folder/'input.json')==data,'new version required')
    else:save(folder/'input.json',data)
    result=[]
    for i,case in enumerate(spec['clusters']):
        sub='g%03d'%i
        rec=local_pass(path,work/origin/sub,folder/sub,refs,seq,case,params)
        result.append(rec)
    accepted=sorted({t['name'] for subset in result for v in subset.values() for t in v['observations'] if t['supported']})
    save(folder/'summary.json',dict(usable=accepted,results=result,missing=m['missing'],registered=m['registered'],main_hash=sha(path/'models.json'),input_hash=sha(folder/'input.json'),role='diagnostic position estimates only'))
    log('supported diagnostic views',len(accepted),len(m['missing']))
if __name__=='__main__':
    s,r,old,new=sys.argv[1:5];check(path_for(s,r),old,new,[3.0,27,.80,.70])
