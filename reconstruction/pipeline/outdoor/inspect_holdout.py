"""Frozen model vs. truly unused shutter times. These measurements are image evidence, not labelled accuracy."""
from coreio import *
from lock_scene import verify
from view import *
from roof_tools import Body
from evidence_tools import local,clip_image
from scipy import ndimage as nd
from PIL import Image

AUDIT_NEAR_M = .02

def undistort(t,pose,folder,limit=1500):
    p=folder/t['rel_path']
    require(t['role']=='check' and p.resolve()==p and sha(p)==t['sha256'],'audit must use an isolated check image')
    raw=cv2.imread(str(p),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    require(raw is not None and list(raw.shape[:2][::-1])==pose['size'],'incorrectly oriented query')
    w,h=pose['size'];s=min(1.,limit/max(h,w));W,H=round(w*s),round(h*s)
    K=np.array(pose['K']);k=np.array(pose['k']);J=K.copy()
    J[0]*=W/w;J[1]*=H/h
    # Numerical scale from undistorted pixel centres. Avoid assuming any ratio to the depth images.
    v,u=np.mgrid[:H,:W];x=(u+.5-J[0,2])/J[0,0];y=(v+.5-J[1,2])/J[1,1]
    d=1.+k[0]*(x*x+y*y)
    xy=np.stack([x*d*K[0,0]+K[0,2]-.5,y*d*K[1,1]+K[1,2]-.5],2).astype('f')
    real=cv2.remap(raw,xy,None,cv2.INTER_LINEAR)
    inside=(xy[:,:,0]>=1)&(xy[:,:,0]<w-2)&(xy[:,:,1]>=1)&(xy[:,:,1]<h-2)
    f=(np.array(pose['R']),np.array(pose['t']),np.array(pose['C']),J,W,H)
    return np.ascontiguousarray(real[:,:,::-1]),inside,f
def filter_tri(tri,cam):
    # Clip back-lying triangles before projection in bounded slabs. Keep triangles crossing the frustum.
    R,t,C,K,w,h=cam;sel=[]
    for pos in range(0,len(tri),120000):
        # All vertices must be outside the same homogeneous half-space.
        # Dividing by a negative depth would reverse the inequalities.
        vertices = tri[pos:pos+120000].astype(float) @ R.T + t
        z = vertices[:, :, 2]
        x = vertices[:, :, 0] * K[0, 0] + K[0, 2] * z
        y = vertices[:, :, 1] * K[1, 1] + K[1, 2] * z
        excluded = ((z < AUDIT_NEAR_M).all(1) | (x < 0).all(1) | (y < 0).all(1)
                    | (x >= w*z).all(1) | (y >= h*z).all(1))
        sel.extend(np.flatnonzero(~excluded)+pos)
    return np.asarray(sel,dtype=int)
def distance(real):
    g=cv2.cvtColor(real,cv2.COLOR_RGB2GRAY);g=cv2.GaussianBlur(g,(5,5),1.)
    edges=cv2.Canny(g,50,110,L2gradient=True)>0
    return cv2.distanceTransform(np.uint8(~edges),cv2.DIST_L2,5)
def boundary(mask,other,dep):
    b=mask&~nd.binary_erosion(mask)
    y,x=np.where(b)
    inside=(x>2)&(x<mask.shape[1]-3)&(y>2)&(y<mask.shape[0]-3)
    b[y[~inside],x[~inside]]=False
    observed=other&(dep>0);return b&observed
def hints(b,d):
    return dict(count=int(b.sum()),distance=stats(d[b]),edge3=float((d[b]<=3.).mean()) if b.any() else None)
def target_compare(bodies,f,real,valid,dist,other):
    a,b=bodies
    pair=[];contours=[];metrics=[];support=[]
    for obj in bodies:
        pic,z,idx=paint(obj.tri,f,uv=obj.color_uv,atlas=obj.atlas,near_z=AUDIT_NEAR_M)
        mask=idx>=0
        ok=valid&(z<=other+.12)&mask
        edge=boundary(mask,ok,z)
        pair.append(pic);contours.append(edge);support.append(ok)
        metrics.append(dict(pixels=int(ok.sum()),outline=hints(edge,dist),masked_mean_absolute_rgb=float(abs(pic[ok].astype('f')-real[ok]).mean()) if ok.any() else None))
    common=support[0]&support[1];union=support[0]|support[1]
    y,x=np.where(union);h,w=valid.shape
    if len(x)<300 or common.sum()<180 or min(np.ptp(y),np.ptp(x))<14:return None,None
    delta=[float(abs(pic[common].astype('f')-real[common]).mean()) for pic in pair]
    crop=np.s_[max(0,y.min()-14):min(h,y.max()+15),max(0,x.min()-14):min(w,x.max()+15)]
    out=np.hstack([clip_image(p[crop],350) for p in [real,*pair]])
    return dict(baseline=metrics[0],proposed=metrics[1],common=int(common.sum()),mae_common=delta),out
def evaluate(root):
    frozen=verify(root);result=load(root/'evaluation/result.json')
    out=root/'evaluation';pics=out/'pairs';pics.mkdir(exist_ok=True)
    if result.get('tested',0)==0:
        save(out/'overlays.json',dict(located=0,count=0,status='no unused shutter times'));return
    require(result['release']==fingerprint(frozen['release']),'wrong model for localization')
    source=load(root/'source.json');allowed={t['name']:t for t in source['files'] if t['role']=='check'}
    require(set(allowed)=={p['name'] for p in result['poses']},'shutter-time accounting')
    keys=load(root/'assembly/domain.json')
    require(not set(allowed)&set(keys['views']),'leaked image')
    mesh=np.load(root/'assembly/render.npz');keys=mesh['id'];index=mesh['index']
    xyz=mesh['xyz'];clr=mesh['rgb'];layers=mesh['layer']
    offset=np.array(load(root/'geometry/extent.json')['bounds'])[[0,2]]
    agent=load(root/'agent/result.json');target=agent.get('id')
    bodies=[Body.read(root/'agent'/kind) for kind in ['initial','final']] if target else None
    label={v['id']:v['cls'] for v in load(root/'assembly/inventory.json')}
    codes=np.array([1 if label.get(k)=='building' else 2 if label.get(k)=='vehicle' else 3 if label.get(k)=='tree' else 0 for k in keys])
    oids=np.flatnonzero(keys==target) if target else np.array([-1])
    idx0=int(oids[0]) if len(oids) else -1
    rows=[];cv2.setNumThreads(2)
    for pose in result['poses']:
        if pose['status']!='located':continue
        n=pose['name'];real,valid,world=undistort(allowed[n],pose,Path(source['root']))
        f=local(world,offset);w,h=f[-2:]
        sel=filter_tri(xyz,f)
        if not len(sel):
            rows.append(dict(name=n,pixels=0,coverage=0.,status='not in reconstruction'));continue
        tri=xyz[sel]
        uv=camera_xyz(tri.astype('d'),f)
        z,idx,bc=raster(uv,w,h,near_z=AUDIT_NEAR_M)
        ok=(idx>=0)&valid
        if not ok.any():rows.append(dict(name=n,pixels=0,coverage=0.,status='no image coverage'));continue
        rgb=np.full_like(real,[237,241,243]);rgb[ok]=flat(tri,clr[sel])[idx[ok]]
        semantic=np.zeros_like(z,'i');semantic[ok]=codes[index[sel[idx[ok]]]]
        dist=distance(real)
        edges=boundary(semantic==1,ok,z)
        ink=real.copy();ink[nd.binary_dilation(edges,iterations=1)]=[250,78,38]
        row=dict(name=n,status='projected',pixels=int(ok.sum()),coverage=ok.sum()/max(1,valid.sum()),building=int((semantic==1).sum()),contour=hints(edges,dist))
        if bodies:
            other=z.copy();seen=index[sel]==idx0
            if seen.any():other=raster(uv[~seen],w,h,near_z=AUDIT_NEAR_M)[0]
            m,ex=target_compare(bodies,f,real,valid,dist,other)
            if m:
                row['refined']=m;writepic(pics/(n+'-detail.jpg'),ex)
        tiled=np.hstack([cv2.resize(pic,(820,round(h*820/w)),interpolation=cv2.INTER_AREA) for pic in [real,rgb,ink]])
        writepic(pics/(n+'-scene.jpg'),tiled,90)
        rows.append(row);log('comparison',n,round(row['coverage'],3),row['building'],row.get('refined',{}).get('common'))
    require(len(rows)==result['located'],'missed localized query')
    target_rows=[v for v in rows if 'refined' in v]
    comparable=[r for r in rows if r.get('contour',{}).get('count',0)>=60]
    summary=dict(count=len(rows),tested=result['tested'],coverage=stats([r['coverage'] for r in rows]),building_frames=len(comparable),edge3=stats([r['contour']['edge3'] for r in comparable]),target=target,refined_frames=len(target_rows),metric_notes='RGB MAE on shared unoccluded projections, 0–255. Contours: image gradients within 3 px at long side 1500. Neither is building accuracy.',
        target_mae=[stats([r['refined']['mae_common'][i] for r in target_rows]) for i in (0,1)],release=fingerprint(frozen['release']),rows=rows)
    require(verify(root)['release']==frozen['release'],'output drift')
    save(out/'overlays.json',summary)
    log('all checked',len(rows),len(target_rows),summary['target_mae'])
if __name__=='__main__':
    root=path_for(*sys.argv[1:])
    with exclusive(root,'postfreeze'):evaluate(root)
