"""Reference-to-query localization loop reused from outdoor/audit_photo.py.
Only use after a hash-checked freeze with the separate evaluation catalog.
"""
from audit_photo import *
def locate(root,src,seq,checks,out):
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
    train.close();query.close()
    return rows
