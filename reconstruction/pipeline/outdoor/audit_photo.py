"""Post-freeze localization only. Query descriptors never enter SfM/MVS/semantic stages."""
from coreio import *
from lock_scene import verify
from ingest import verified
from dense import quality
from collections import Counter,defaultdict
from functools import lru_cache
import cv2,sqlite3,pycolmap as pc
def make_db(root,out,src,checks):
    db=out/'query.db';pics=out/'photos';pics.mkdir(parents=True,exist_ok=True)
    raw=Path(src['root'])
    for f in checks:
        srcfile=raw/f['rel_path'];dest=pics/f['name']
        require(srcfile.resolve()==srcfile and sha(srcfile)==f['sha256'],'query mismatch')
        if not dest.is_symlink():dest.symlink_to(srcfile)
        require(dest.resolve()==srcfile,'wrong query path')
    require({f.name for f in pics.iterdir()}=={f['name'] for f in checks},'unexpected files in query set')
    if not (out/'query.json').exists():
        opt=pc.FeatureExtractionOptions(num_threads=5,max_image_size=1600);opt.sift.max_num_features=3200
        pc.extract_features(db,pics,camera_mode=pc.CameraMode.PER_IMAGE,extraction_options=opt,device=pc.Device.cpu)
        with sqlite3.connect(db) as c:ids={n:k for n,k in c.execute('select images.name,keypoints.rows from images join keypoints using(image_id)')}
        require(set(ids)=={q['name'] for q in checks},'incomplete query features')
        save(out/'query.json',dict(source=src['digest'],features=ids))
    require(load(out/'query.json')['source']==src['digest'],'wrong source')
    return db
def read(c,name):
    row=c.execute('select d.rows,d.cols,d.data,k.cols,k.data from images i join descriptors d using(image_id) join keypoints k using(image_id) where i.name=?',(name,)).fetchone()
    require(row is not None,'unknown descriptor set')
    n,m,ds,cols,kp=row
    return np.frombuffer(kp or b'',np.float32).reshape(n,cols)[:,:2].copy(),np.frombuffer(ds or b'',np.uint8).reshape(n,m).astype('f')
def focal_cam(c):
    require(c.model_name=='SIMPLE_RADIAL','unknown query camera model')
    return c.calibration_matrix(),np.array([c.params[3],0.,0.,0.,0.],float)
def cross(p):
    return float(cv2.contourArea(cv2.convexHull(p.astype('f')))) if len(p)>=3 else 0.
def estimate(xyz,xy,K,k,w,h):
    rec={'matched':len(xy),'status':'too_few'}
    if len(xy)<15:return rec
    cv2.setRNGSeed(73);limit=max(2.5,4.0*max(w,h)/5280.)
    ok,r,t,inl=cv2.solvePnPRansac(xyz,xy,K,k,iterationsCount=1200,reprojectionError=limit,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl)<6:return dict(rec,status='no_pose')
    i=inl.ravel()
    r,t=cv2.solvePnPRefineLM(xyz[i],xy[i],K,k,r,t)
    R=cv2.Rodrigues(r)[0];t=t.ravel();C=-R.T@t
    pr=cv2.projectPoints(xyz,r,t,K,k)[0].reshape(-1,2)
    err=np.linalg.norm(pr-xy,axis=1)
    ii=(err<=limit)&((xyz@R[2]+t[2])>0)
    frac=ii.mean();span=cross(xy[ii])/(w*h)
    state='located' if ii.sum()>=15 and frac>=.15 and span>=.03 else 'weak_support'
    rec.update(status=state,inliers=ii.sum(),fraction=frac,coverage=span,R=R,t=t,C=C,K=K,k=k,size=[w,h],threshold_px=limit,error=stats(err[ii]),all_matches=stats(err))
    return rec
def choose(records):
    # Both indices are unique. Ambiguous pairs are rejected, never duplicated as PnP inputs.
    tally=Counter(records);cand=defaultdict(list);back=defaultdict(list)
    for (j,p),n in tally.items():cand[j].append((n,p));back[p].append((n,j))
    def best(items):
        a=sorted(items,reverse=True)
        return a[0][1] if len(a)==1 or a[0][0]>a[1][0] else None
    selected=[]
    for j,li in cand.items():
        p=best(li)
        if p is not None and best(back[p])==j:selected.append((j,p))
    return sorted(selected)
def reference_rank(t,cands):
    def num(b):return int(Path(b['name']).stem[1:])
    def focus(b):
        p=np.array([b['x'],b['y']]);yaw=b.get('gimbal_yaw');pitch=b.get('gimbal_pitch');h=b.get('rel_alt')
        if yaw!=None and pitch!=None and pitch< -10 and h is not None:
            a=np.radians(yaw);p=p+np.array([np.sin(a),np.cos(a)])*np.clip(h/np.tan(np.radians(-pitch)),0,400)
        return p
    nr=sorted(cands,key=lambda f:abs(num(f)-num(t)))
    nn=[q for q in cands if 'x' in q and 'y' in q]
    if not nn or t.get('lat') is None or t.get('lon') is None:return nr[:16]
    near=sorted(nn,key=lambda q:(q['lat']-t['lat'])**2+(.7*(q['lon']-t['lon']))**2)
    pick=nr[:6]+near[:12]
    return list({r['name']:r for r in pick}.values())
def evaluation(root):
    frozen=verify(root);src,seq=verified(root)
    checks=[q for q in src['files'] if q['role']=='check']
    require(not {t['sha256'] for t in checks}&{t['sha256'] for t in seq},'duplicate check')
    out=root/'evaluation';out.mkdir(exist_ok=True)
    if not checks:
        save(out/'result.json',dict(status='no unseen images',tested=0,located=0));return
    db=make_db(root,out,src,checks)
    m=pc.Reconstruction(root/'metric')
    reg={m.images[i].name:m.images[i] for i in m.reg_image_ids()}
    require(set(reg)<={f['name'] for f in seq},'query in model')
    train=sqlite3.connect('file:'+str(root/'matches.db')+'?mode=ro&immutable=1',uri=True)
    query=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
    @lru_cache(maxsize=32)
    def index(name):
        pts,desc=read(train,name);im=reg[name]
        require(len(pts)==im.num_points2D(),'feature sequence')
        ids=np.array([p.point3D_id if p.has_point3D() else -1 for p in im.points2D],np.int64)
        jj=ids>=0
        if jj.sum()<2:return None,None
        require(np.allclose(np.array([p.xy for p in im.points2D]),pts,atol=.01),'descriptor index mismatch')
        search=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48))
        search.add([desc[jj]]);search.train()
        return search,ids[jj]
    cv2.setNumThreads(2);rows=[];cv2.setRNGSeed(74)
    for t in checks:
        nearby=reference_rank(t,[q for q in seq if q['name'] in reg])
        calibrated=[q for q in nearby if q['camera']==t['camera']]
        if not calibrated:
            calibrated=[q for q in seq if q['name'] in reg and q['camera']==t['camera']]
        if not calibrated:rows.append(dict(name=t['name'],status='no_calibration'));continue
        cam=reg[calibrated[0]['name']].camera;K,k=focal_cam(cam)
        require((cam.width,cam.height)==(t['w'],t['h']),'query/calibration shape')
        pts,d=read(query,t['name']);found=[]
        for ref in nearby:
            search,idx=index(ref['name'])
            if search is None or len(d)==0:continue
            for a,b in search.knnMatch(d,k=2):
                if a.distance<.74*b.distance:found.append((a.queryIdx,int(idx[a.trainIdx])))
        pp=choose(found)
        xy=np.array([pts[j] for j,p in pp],float);xyz=np.array([m.points3D[p].xyz for j,p in pp],float)
        res=estimate(xyz,xy,K,k,t['w'],t['h'])
        res.update(name=t['name'],refs=[r['name'] for r in nearby],features=len(d))
        o=src['origin']
        if res['status']=='located' and all(t.get(key)!=None for key in ['lat','lon',o['alt']]):
            geo=np.array([(t['lon']-o['latlon'][1])*o['xy_per_degree'][0],(t['lat']-o['latlon'][0])*o['xy_per_degree'][1],t[o['alt']]-o['z_offset']])
            res.update(delta=res['C']-geo,geotag=geo)
        log(t['name'],res['status'],len(pp),res.get('inliers'),res.get('coverage'))
        rows.append(res);save(out/'poses.partial.json',rows)
    good=[row for row in rows if row['status']=='located'];d=np.array([row['delta'] for row in good if 'delta' in row])
    rec=dict(source=frozen['source'],release=fingerprint(frozen['release']),status='complete',tested=len(rows),located=len(good),reference=src['origin']['source'],geotag_count=len(d),geotag_residual_m=quality(d) if len(d) else None,median_inlier_residual_px=stats([q['error']['p50'] for q in good]),coverage=stats([q['coverage'] for q in good]),poses=rows)
    train.close();query.close()
    require(verify(root)['release']==frozen['release'],'release changed')
    save(out/'result.json',rec);log('located',len(good),len(rows),rec['geotag_residual_m'])
if __name__=='__main__':
    root=path_for(*sys.argv[1:])
    with exclusive(root,'evaluating'):evaluation(root)
