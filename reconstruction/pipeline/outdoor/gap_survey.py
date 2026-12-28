"""Independent, in-split local mapping for gaps in a single outdoor flight. Does not write parent poses."""
from coreio import *
import sqlite3,pycolmap as pc
from diagnose_gaps import footprint, registration_ledger
from dense import estimate
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import cv2
def group_jobs(s,m):
    t={r['name']:r for r in s['files'] if r['role']=='model'}
    bad={n for n in m['missing']}
    require(bad<=t.keys() and m['source']==s['digest']==fingerprint(s['files']),'invalid training subset')
    jobs=[]
    for g in sorted({t[q]['camera'] for q in bad}):
        known={n:footprint(r) for n,r in t.items() if r['camera']==g}
        have={n:q for n,q in known.items() if q is not None}
        todo=bad&have.keys()
        if not todo:continue
        while todo:
            frontier=[min(todo)];group=set(frontier);todo-=group
            while frontier:
                anchor=frontier.pop()
                pts=[n for n in sorted(todo) if np.linalg.norm(np.subtract(have[n],have[anchor]))<=36.]
                group.update(pts);frontier.extend(pts);todo-=set(pts)
            if len(group)>24:
                log('spatial cluster too large for local survey',len(group));continue
            tree=cKDTree([have[n] for n in group])
            pitch=float(np.median([t[n].get('gimbal_pitch') or -85 for n in group]))
            candidates=[]
            for n in have:
                if n in bad:continue
                angle=abs((t[n].get('gimbal_pitch') or -85)-pitch)
                distance=tree.query(have[n])[0]
                if angle<20. and distance<150:candidates.append((distance+.6*angle,n))
            refs=[n for d,n in sorted(candidates)[:24]]
            if len(refs)>=8:jobs.append(dict(camera=g,targets=sorted(group),references=sorted(refs)))
    return jobs
def align_model(a,b,known):
    shared=sorted(known&set(a)&set(b))
    if len(shared)<8:return None,dict(anchors=len(shared),ok=False,reason='not enough registered support')
    A=np.array([a[n].projection_center() for n in shared]);B=np.array([b[n].projection_center() for n in shared])
    hold=np.arange(len(A))%4==0
    try:s,inliers=estimate(A[~hold],B[~hold])
    except (ValueError,RuntimeError):return None,dict(anchors=len(shared),ok=False,reason='degenerate transformation')
    M=s.matrix()[:,:3];R=s.rotation.matrix()
    d=np.linalg.norm(A@M.T+s.translation-B,axis=1)
    r=np.asarray([np.rad2deg(Rotation.from_matrix(a[n].cam_from_world().rotation.matrix()@R.T@b[n].cam_from_world().rotation.matrix().T).magnitude()) for n in shared])
    info=dict(anchors=len(A),fitted=int(inliers.sum()),tests=int(hold.sum()),center=stats(d[hold]),angle=stats(r[hold]),non_test=stats(d[~hold]),test_ids=[n for n,f in zip(shared,hold) if f],matrix=s.matrix())
    info['ok']=bool(info['center']['p90']<=.5 and info['angle']['p90']<=1.5)
    return s,info
def coverage(im):
    pts=np.array([p.xy for p in im.points2D if p.has_point3D()],np.float32)
    span=0. if len(pts)<3 else cv2.contourArea(cv2.convexHull(pts))/(im.camera.width*im.camera.height)
    return len(pts),span
def compare_global(world,m,new,refs):
    loc={m.images[i].name:m.images[i] for i in m.reg_image_ids()}
    err=m.compute_mean_reprojection_error()
    tr,h=align_model(loc,world,set(refs))
    usable=h['ok'] and err<=2.5
    tests=[]
    for n in new:
        if n not in loc:
            tests.append(dict(name=n,resolved=False,supported=False));continue
        im=loc[n];count,area=coverage(im)
        x=dict(name=n,resolved=True,points=count,spread=area,supported=bool(usable and count>=40 and area>=.03))
        if x['supported']:
            x['C']=tr.matrix()[:,:3]@im.projection_center()+tr.translation
            x['R']=im.cam_from_world().rotation.matrix()@tr.rotation.matrix().T
        tests.append(x)
    return dict(transform=h,observations=tests,registered=len(loc),points=m.num_points3D(),mean_reprojection_px=err)
def run(root,label,side=3360,features=11000):
    s=load(root/'source.json');first=load(root/'models.json')
    rows = registration_ledger(s, first)
    main = sha(root / "models.json")
    plans=group_jobs(s,first)
    require(re.fullmatch('[a-zA-Z0-9_-]+',label),'bad diagnostic name')
    folder=root/'local_recovery'/label;folder.mkdir(exist_ok=True,parents=True)
    spec=dict(source=s['digest'],aligned=sha(root/'alignment.json'),clusters=plans,side=side,features=features,program=sha(__file__),policy=sha(X/'COVERAGE.md'))
    if (folder/'plan.json').exists():require(load(folder/'plan.json')==spec,'changed context')
    else:save(folder/'plan.json',spec)
    planned = [n for plan in plans for n in plan["targets"]]
    require(len(planned) == len(set(planned)) and set(planned) <= set(first["missing"]),
            "overlapping local target groups")

    def finish(usable, episodes):
        require(main == sha(root / "models.json") and spec == load(folder / "plan.json"),
                "local diagnostic inputs changed")
        status = "complete" if plans else ("no_eligible_reference_group" if first["missing"] else "no_gaps")
        save(folder / "summary.json", dict(
            usable=sorted(usable), episodes=episodes, missing=first["missing"],
            registered=first["registered"], main_hash=main, input_hash=sha(folder / "plan.json"),
            planned=sorted(planned), unplanned=sorted(set(first["missing"]) - set(planned)),
            status=status, scope="Diagnostic poses only. No change to primary dense geometry."))

    if not plans:
        log("nothing eligible for local checks")
        finish([], [])
        return
    master=pc.Reconstruction(root/'metric')
    refs={master.images[i].name:master.images[i] for i in master.reg_image_ids()}
    require(set(refs)==set(rows)-set(first['missing']),'registered mismatch')
    outcomes=[];success=set()
    for j,plan in enumerate(plans):
        d=folder/('g%03d'%j);d.mkdir(exist_ok=True)
        db=d/'features.db';photos=d/'photos';photos.mkdir(exist_ok=True)
        names=sorted(plan['references']+plan['targets'])
        log('training tile',j,len(plan['targets']),len(names))
        for n in names:
            p=root/'photos'/n;dest=photos/n
            require(n in rows and sha(p)==rows[n]['sha256'],'source or role changed')
            if not dest.is_symlink():dest.symlink_to(p)
            require(dest.resolve()==p.resolve(),'link changed')
        require(set(p.name for p in photos.iterdir())==set(names),'extra tile input')
        camera=refs[plan['references'][0]].camera
        require(all((rows[n]['w'],rows[n]['h'])==(camera.width,camera.height) for n in names),'group calibration')
        reader=pc.ImageReaderOptions(camera_model=camera.model_name,camera_params=','.join(map(str,camera.params)))
        if not (d/'features.json').exists():
            opt=pc.FeatureExtractionOptions(num_threads=5,max_image_size=side);opt.sift.max_num_features=features
            pc.extract_features(db,photos,image_names=names,camera_mode=pc.CameraMode.SINGLE,reader_options=reader,extraction_options=opt,device=pc.Device.cpu)
            with sqlite3.connect(db) as c:counts=dict(c.execute('select i.name,k.rows from images i join keypoints k using(image_id)'))
            require(set(counts)==set(names),'incomplete features')
            save(d/'features.json',counts)
        if not (d/'pairs.json').exists():
            pc.match_exhaustive(db,matching_options=pc.FeatureMatchingOptions(num_threads=6),device=pc.Device.cpu)
            with sqlite3.connect(db) as c:total,n=c.execute('select count(*),sum(case when rows>=15 then 1 else 0 end) from two_view_geometries').fetchone()
            save(d/'pairs.json',dict(tested=total,valid=n))
        if not (d/'local.json').exists():
            sparse=d/'sparse';sparse.mkdir(exist_ok=True)
            options=pc.IncrementalPipelineOptions();options.num_threads=6;options.random_seed=73;options.mapper.random_seed=73;options.triangulation.random_seed=73
            options.ba_refine_focal_length=False;options.ba_refine_principal_point=False;options.ba_refine_extra_params=False
            maps=pc.incremental_mapping(db,photos,sparse,options)
            results={}
            for key,m in maps.items():
                require(all(np.allclose(v.params,camera.params,atol=.0001) for v in m.cameras.values()),'intrinsics changed')
                results[str(key)]=compare_global(refs,m,plan['targets'],plan['references'])
            save(d/'local.json',results)
        data=load(d/'local.json')
        for value in data.values():success.update(r['name'] for r in value['observations'] if r['supported'])
        outcomes.append(dict(targets=plan['targets'],results=data,pairs=load(d/'pairs.json')))
        log('outcome',j,sorted(success))
    require(not set(refs)&success,'unexpected secondary shot')
    finish(success, outcomes)
    log('local poses',len(success),len(first['missing']))
if __name__=='__main__':
    a,b,c,*params=sys.argv[1:]
    run(path_for(a,b),c,*map(int,params))
