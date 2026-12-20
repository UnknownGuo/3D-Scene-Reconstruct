"""Read-only public coarse-scene evidence bridge. No prior detail outputs are used.

CLI:
  python src/evidence.py prepare SITE/BATCH:BUILDING JOB_DIR
  python src/evidence.py image SITE/BATCH:BUILDING JOB_DIR FRAME full|crop|depth|raw
The caller controls JOB_DIR. Pass untrusted arguments as separate argv strings.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[1]
JOBS = Path(os.environ.get('BA_JOBS', BASE.parent / 'outdoor/jobs')).expanduser().resolve()
PUBLIC = Path(os.environ.get('RECON_UAV_DIR', BASE.parents[1] / 'public_uav')).expanduser().resolve()
KEY = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,62}')
FRAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,126}\.(?:JPG|JPEG|PNG)', re.I)
VERSION = 1


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(',', ':'), ensure_ascii=False).encode()


def write(p, blob):
    need(not p.is_symlink(), 'symlink output not allowed')
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(blob)
    try:
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)


def directory(job, sub):
    p = Path(job).absolute() / sub
    need(p.resolve() == p and '..' not in p.parts, 'unsafe job path')
    need(any(p.parent.is_relative_to(BASE/k) and p.parent != BASE/k for k in ('tests','runs')),
         'job must be an isolated subdirectory in runs or tests')
    p.mkdir(parents=True, exist_ok=True)
    return p


def target_root(target):
    site, batch, label = re.split('[:/]', target) if target.count('/') == target.count(':') == 1 else ('','','')
    need(all(KEY.fullmatch(k) for k in (site,batch,label)) and target == f'{site}/{batch}:{label}',
         'expected SITE/BATCH:BUILDING')
    root = JOBS/site/batch
    need(root == root.resolve() and root.is_dir(), 'unknown scene')
    return root,label


def src(root, rel):
    """Coarse forks may share files with another batch of the same flight only."""
    p = (root / rel).resolve()
    tail = p.relative_to(root.parent).parts
    need(tail and KEY.fullmatch(tail[0]) and tail[1:] == Path(rel).parts, 'unexpected input link')
    return p


def coarse(root, label):
    qa = read(src(root,'assembly/qa.json'))
    info = read(src(root,'assembly/coarse.json'))
    scene = src(root,'assembly/Scene.blend')
    inventory = src(root,'assembly/inventory.json')
    mesh = src(root,'assembly/solids.npz')
    need(not qa['errors'] and sha(scene) == qa['sha'], 'coarse scene failed validation')
    need(sha(inventory) == info['inventory'] and sha(mesh) == info['mesh_sha'], 'coarse inventory changed')
    rows = [r for r in read(inventory) if r['id']==label and r['cls']=='building']
    need(len(rows)==1 and rows[0]['status'] != 'candidate', 'building not confirmed or unknown')
    row = rows[0]
    with np.load(mesh,allow_pickle=False) as m:
        offset = np.array([*row['center'],row['bottom']])
        vertices = m[row['mesh']+'v'].astype(float)+offset
        faces = m[row['mesh']+'f']
    need(vertices.ndim==faces.ndim==2 and vertices.shape[1]==faces.shape[1]==3 and len(faces)
         and np.isfinite(vertices).all() and np.issubdtype(faces.dtype,np.integer)
         and faces.min()>=0 and faces.max()<len(vertices),'invalid coarse mesh')
    scene_id = root.relative_to(JOBS).as_posix()
    return dict(version=VERSION,scene=scene_id,id=label,target=f'{scene_id}:{label}',units='m',
                vertices=vertices.tolist(),faces=faces.tolist(),bounds=[vertices.min(0).tolist(),vertices.max(0).tolist()],
                polygon=json.loads(row['polygon']),mesh_origin=offset.tolist(),coarse_sha256=qa['sha'],
                inventory_sha256=info['inventory'],solids_sha256=info['mesh_sha'],status=row['status'],
                notes=row.get('review'),clipped=bool(row.get('clipped')),support_group=row.get('support_group'),
                views=[])

def approved(source, plan, rectified, depth):
    """The signed training allowlist is authoritative, independent of any past edits."""
    files = source['files']
    digest = hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    need(digest == source['digest'] == plan['source'],'source binding changed')
    allowed = {e['name']:e for e in files if e['role']=='model'}
    excluded = {e['sha256'] for e in files if e['role']!='model'}
    need(len({e['name'] for e in files})==len(files),'duplicate source names')
    rect = rectified['images']
    depths = {row['name']:row for row in depth['frames']}
    need(set(rect)==set(depths)==set(plan['images']) and len(depths)==len(depth['frames']) and
         len(rect)==len(plan['images'])>0,'registered image manifests disagree')
    for name in rect:
        need(name in allowed and FRAME.fullmatch(name) and allowed[name]['sha256'] not in excluded,
             'frame outside model split or duplicate of excluded data')
    return {n:(allowed[n],rect[n],depths[n]) for n in rect}


def manifest(root):
    source,plan,alignment,extent,rectified,depth = (
        read(src(root,key+'.json')) for key in ('source','dense_plan','alignment','geometry/extent','undistorted','depth'))
    need(source['key']==root.parent.name and alignment['source']==source['digest'] and
         plan['alignment']==sha(src(root,'alignment.json')) and extent['metric']==alignment['projection'],
         'source/camera/coordinate binding changed')
    o = [extent['bounds'][0],extent['bounds'][2],0.]
    return source,approved(source,plan,rectified,depth),o


def cameras(root,allowed,offset):
    import pycolmap as pc
    folder = src(root,'mvs/sparse')
    for p in folder.iterdir():
        need(not p.is_symlink(),'camera entries must not redirect')
    data = pc.Reconstruction(folder)
    rows = sorted((im for im in data.images.values() if im.has_pose),key=lambda im:im.name)
    need([im.name for im in rows]==sorted(allowed),'sparse poses disagree with train split')
    for im in rows:
        cam = im.camera
        dims = [cam.width,cam.height]
        need(cam.model_name=='PINHOLE' and allowed[im.name][2]['size']==dims,
             'expected calibrated PINHOLE work camera and matched depth')
        pose = im.cam_from_world()
        R = pose.rotation.matrix()
        t = pose.translation + R@offset
        K = cam.calibration_matrix()
        yield dict(name=im.name,width=cam.width,height=cam.height,K=K.tolist(),R=R.tolist(),
                   t=t.tolist(),center=(-R.T@t).tolist(),model='PINHOLE')


def read_depth(root,name,rec):
    need(FRAME.fullmatch(name) and rec['name']==name,'invalid depth frame')
    path = src(root,'mvs/stereo/depth_maps/'+name+'.geometric.bin')
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==rec['z_sha'],'depth changed')
    w,h = rec['size']
    header = f'{w}&{h}&1&'.encode('ascii')
    need(raw.startswith(header) and len(raw)==len(header)+4*w*h,'invalid depth shape')
    return np.frombuffer(raw,dtype='<f4',offset=len(header)).reshape(h,w)


def read_color(root,name,digest):
    need(FRAME.fullmatch(name),'invalid work frame')
    path = src(root,'mvs/images/'+name)
    need(sha(path)==digest,'rectified image changed')
    with Image.open(path) as pic:
        return pic.convert('RGB')


def raw_color(root,source,rec,view):
    import pycolmap as pc
    rawroot = Path(source['root']).resolve()
    expected = (rawroot/rec['rel_path']).resolve()
    need(expected.is_relative_to(rawroot) and rawroot.is_relative_to(PUBLIC) and
         (root/'photos'/rec['name']).resolve()==expected,'raw path outside approved image root')
    need(sha(expected)==rec['sha256'],'raw photo changed')
    with Image.open(expected) as im:
        result = im.convert('RGB')
        result.info.clear()
    folder = src(root,'metric')
    alignment = read(src(root,'alignment.json'))
    need(not any(p.is_symlink() for p in folder.iterdir()),'unsafe metric camera link')
    for f in ('cameras.txt','images.txt'):
        need(sha(folder/f)==alignment['hashes'][f],'raw calibration changed')
    model = pc.Reconstruction(folder)
    image = model.find_image_with_name(rec['name'])
    need(image is not None and image.has_pose,'no raw pose')
    camera = image.camera
    R = np.asarray(view['R'])
    offset = [*read(src(root,'geometry/extent.json'))['bounds'][::2],0.]
    need(result.size==(camera.width,camera.height) and
         np.allclose(image.cam_from_world().matrix(),np.column_stack([R,view['t']-R@offset]),atol=1e-7,rtol=0),
         'raw pose or resolution mismatch')
    return result,dict(model=camera.model_name,params=camera.params.tolist(),K=camera.calibration_matrix().tolist(),
                       distortion='COLMAP camera.params; apply raw lens model before the pixel projection')


def project(points,view):
    camera = np.asarray(points)@np.asarray(view['R']).T + view['t']
    z = camera[:,2]
    homogeneous = camera@np.asarray(view['K']).T
    return homogeneous[:,:2]/np.maximum(z[:,None],.001),z


def rectangle(xy,w,h,pad=0.):
    a,b = xy.min(axis=0),xy.max(axis=0)
    low,high = np.maximum(0,np.floor(a-pad)),np.minimum([w,h],np.ceil(b+pad))
    return np.r_[low,high].astype(int).tolist() if (high>low).all() else None


def nearest_depth(triangles,origin,directions):
    """Intersect rays with actual coarse triangles; distance is camera Z (unscaled ray)."""
    near = np.full(len(directions),np.inf)
    for a,b,c in triangles:
        e,f = b-a,c-a
        n = np.cross(e,f)
        den = directions@n
        delta = origin-a
        good = abs(den)>1.e-10
        inv = np.divide(1.,den,out=np.zeros_like(den),where=good)
        u = directions@np.cross(delta,f)*inv
        v = directions@np.cross(e,delta)*inv
        z = -float(delta@n)*inv
        take = good & (u>=-1.e-7) & (v>=-1.e-7) & (u+v<=1.0000001) & (z>0)
        near[take] = np.minimum(near[take],z[take])
    return near


def probe(view,xyz,triangles,fetch,footprint):
    """Estimate occlusion and generate traceable samples only inside projected geometry."""
    import shapely
    w,h = view['width'],view['height']
    xy,z = project(xyz,view)
    view.update(score=0.,crop=None,projected_pixels=0,depth_support=None,
                foreground_fraction=None,depth_valid_fraction=None)
    if z.max()<=0:
        return None
    box = rectangle(xy,w,h) if z.min()>.01 else [0,0,w,h]
    if not box:
        return None
    x0,y0,x1,y1 = box
    cols = np.linspace(x0,x1-1,min(x1-x0,72)).round().astype(int)
    rows = np.linspace(y0,y1-1,min(y1-y0,72)).round().astype(int)
    x,y = (a.ravel() for a in np.meshgrid(cols,rows))
    pix = np.column_stack((x+.5,y+.5,np.ones(len(x))))
    rays = pix @ np.linalg.inv(view['K']).T @ view['R']
    centre = np.asarray(view['center'])
    pred = nearest_depth(triangles,centre,rays)
    mask = np.isfinite(pred)
    if not mask.any():
        return None
    view['crop'] = rectangle(xy,w,h,max(12.,.13*max(x1-x0,y1-y0))) if z.min()>.01 else box
    size = (x1-x0)*(y1-y0)*float(mask.mean())
    view['projected_pixels'] = round(size)
    actual = fetch()[y,x]
    valid = mask & np.isfinite(actual) & (actual>0)
    n = int(valid.sum())
    view['depth_valid_fraction'] = round(float(n/mask.sum()),5)
    if n==0:
        return None
    discrepancy = actual[valid]-pred[valid]
    front = float((discrepancy<-.8).mean())
    support = float((np.abs(discrepancy)<=.8).mean())
    view.update(foreground_fraction=round(front,5),depth_support=round(support,5),
                depth_delta_p50_m=round(float(np.median(discrepancy)),4))
    points = centre+rays[valid]*actual[valid,None]
    region = (points[:,2]>=xyz[:,2].min()-.3) & (points[:,2]<=xyz[:,2].max()+max(3.,np.ptp(xyz[:,2])*.45))
    region &= shapely.intersects_xy(footprint,points[:,0],points[:,1])
    view['score'] = round(float(np.sqrt(size/(w*h)) * np.sqrt(view['depth_valid_fraction']) *
        (.18+.42*support+.40*region.mean()) * (.5+.5*(1-front))),7)
    # Foreground can be relief, vegetation, or another surface. Preserve that uncertainty.
    if not region.any():
        return None
    picks = np.flatnonzero(region)
    if len(picks)>400:
        picks = np.random.default_rng(73).choice(picks,400,replace=False)
    return np.column_stack((points[picks],x[valid][picks],y[valid][picks]))


def order_views(views,centre):
    """Give early slots to a diverse set of directions. Retain every registered view."""
    pool = sorted(views,key=lambda v:(-v['score'],v['name']))
    chosen,axes = [],[]
    while pool and pool[0]['score']>0 and len(chosen)<9:
        def direction(v):
            d = np.subtract(v['center'],centre)
            return d / max(np.linalg.norm(d),1.e-8)
        def gain(v):
            angle = min((np.linalg.norm(direction(v)-ax) for ax in axes),default=1.)
            return v['score']*(.09+.91*min(1.,angle/.8))
        best = max(range(len(pool)),key=lambda i:gain(pool[i]))
        v = pool.pop(best)
        axes.append(direction(v)); chosen.append(v)
    return chosen+pool,len(chosen)

def image_bytes(im,kind):
    from io import BytesIO
    output = BytesIO()
    if kind=='PNG':
        im.save(output,format=kind)
    else:
        im.save(output,format=kind,quality=96,subsampling=0)
    return output.getvalue()


def contact(root,views,allowed):
    canvas = Image.new('RGB',(3*460,3*350),(239,240,236))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    for i,v in enumerate(views):
        pic = read_color(root,v['name'],allowed[v['name']][1])
        need(pic.size==(v['width'],v['height']),'contact image size')
        tile = pic.crop(v['crop'])
        tile = tile.resize((round(tile.width*min(444/tile.width,300/tile.height)),
                            round(tile.height*min(444/tile.width,300/tile.height))),Image.Resampling.LANCZOS)
        x,y = (i%3)*460,(i//3)*350
        canvas.paste(tile,(x+230-tile.width//2,y+160-tile.height//2))
        fraction = v['depth_support']
        support = f'{100*fraction:.0f}%' if fraction is not None else 'n/a'
        draw.text((x+10,y+315),f"{i+1:02}    {v['name']}    depth match {support}",
                  font=font,fill=(11,54,62))
    return image_bytes(canvas,'JPEG')


def prepare(target,job):
    import shapely
    root,label = target_root(target)
    out = directory(job,'input')
    path = out/'asset.json'
    if path.exists():
        need(not path.is_symlink() and read(path)['target']==target,'job already belongs to another target')
    asset = coarse(root,label)
    source,allowed,offset = manifest(root)
    xyz = np.asarray(asset['vertices'])
    triangles = xyz[asset['faces']]
    footprint = shapely.from_geojson(json.dumps(asset['polygon'])).buffer(.70)
    views = []
    observations = []
    for v in cameras(root,allowed,offset):
        name = v['name']
        result = probe(v,xyz,triangles,lambda:read_depth(root,name,allowed[name][2]),footprint)
        views.append(v)
        if result is not None:
            observations.extend(f'{x:.5f},{y:.5f},{z:.5f},{name},{int(u)},{int(w)}\n'
                                for x,y,z,u,w in result)
    ordered,k = order_views(views,np.mean(asset['bounds'],axis=0))
    need(k>0 and observations,'no usable development depth for this object')
    sheet = contact(root,ordered[:k],allowed)
    samples = ('x,y,z,frame,col,row\n'+''.join(observations)).encode()
    asset.update(views=ordered,source_digest=source['digest'],local_to_flight_translation_m=offset,
        contact_frames=[v['name'] for v in ordered[:k]],contact_sha256=hashlib.sha256(sheet).hexdigest(),
        contact_description='Row-major, native camera orientation. Labels report MVS agreement with coarse mesh.',
        samples=dict(path='samples.csv',count=len(observations),sha256=hashlib.sha256(samples).hexdigest(),
            meaning='Observed MVS hits from model frames, sampled on rays through old mesh near footprint. '
            'Includes outliers and obstruction. Repeated observations are not independent. col,row are zero-based pixel indices.'),
        projection='Local east,north,up metres. Column vectors P=R@X+t. uv=(K@P)[:2]/P[2]. '
                   'Camera +X right,+Y down,+Z forward. Pixel centres at i+0.5,j+0.5. '
                   'K,width,height belong to the undistorted working frame. crop is half-open [left,top,right,bottom].',
        ranking='Projected area, depth support, and footprint agreement. First contact rows diversify directions. '
                'crop=null means no projected coarse surface on the probe grid; the frame can still be read.',
        visibility='depth_valid_fraction counts rays with valid MVS depth on the projected mesh. '
                   'depth_support and foreground_fraction are fractions of valid probes within +/-0.8 m and over 0.8 m '
                   'closer than coarse, respectively. Relief or foreground can explain disagreement. Not external accuracy.',
        attribution='AIDroneMap / ITALDRONI, CC BY 4.0. Development photos, cropped and resampled.')
    for p,b in ((out/'contact.jpg',sheet),(out/'samples.csv',samples),(path,encode(asset))):
        if p.exists():
            need(not p.is_symlink() and sha(p)==hashlib.sha256(b).hexdigest(),'input changed, use a new job')
        else:
            write(p,b)
    return dict(path=str(path),id=label,views=len(ordered),samples=len(observations),
                contact=str(out/'contact.jpg'),frames=asset['contact_frames'])


def image(target,job,name,mode):
    need(FRAME.fullmatch(name) and mode in ('raw','full','crop','depth'),'invalid frame or mode')
    root,_ = target_root(target)
    source,allowed,offset = manifest(root)
    need(name in allowed,'not a registered modeling frame')
    original,digest,rec = allowed[name]
    path = directory(job,'input')/'asset.json'
    need(path.is_file() and not path.is_symlink(),'prepare required')
    asset = read(path)
    need(asset['target']==target and asset['source_digest']==source['digest']
         and asset['local_to_flight_translation_m']==offset,'task/source mismatch')
    view = next((v for v in asset['views'] if v['name']==name),None)
    need(view is not None,'unlisted view')
    K = np.asarray(view['K']).copy()
    meta = dict(name=name,mode=mode,R=view['R'],t=view['t'],model='PINHOLE')
    if mode=='raw':
        pic,cal = raw_color(root,source,original,view)
        meta.update(cal)
    else:
        if mode=='depth':
            z = read_depth(root,name,rec)
            good = np.isfinite(z) & (z>0)
            codes = np.zeros(z.shape,np.uint16)
            # Full linear range. Zero is invalid. Near surfaces are brighter.
            if good.any():
                lo,hi = map(float,(z[good].min(),z[good].max()))
                step = max(hi-lo,1.e-6)/65534.
                codes[good] = np.clip(np.round((hi-z[good].astype(float))/step)+1,1,65535).astype(np.uint16)
            else:
                hi,step = 0.,0.
            pic = Image.fromarray(codes)
            meta.update(max_z_m=hi,step_m=step,meaning='16-bit PNG. 0 invalid, Z metres = max_z_m - (code-1)*step_m.')
        else:
            pic = read_color(root,name,digest)
        need(pic.size==(view['width'],view['height']),'work image size')
        if mode=='crop':
            need(view['crop'] is not None,'outside target projection; request full')
            pic = pic.crop(view['crop'])
            K[:2,2] -= view['crop'][:2]
            meta['crop'] = view['crop']
        meta['K'] = K.tolist()
    out = directory(job,'evidence')/(name+'.'+mode+('.png' if mode=='depth' else '.jpg'))
    write(out,image_bytes(pic,'PNG' if mode=='depth' else 'JPEG'))
    return dict(path=str(out),width=pic.width,height=pic.height,**meta)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='op',required=True)
    for op in ('prepare','image'):
        p = cmd.add_parser(op)
        p.add_argument('target')
        p.add_argument('job')
        if op=='image':
            p.add_argument('frame')
            p.add_argument('mode',choices=['full','crop','depth','raw'])
    args = parser.parse_args()
    result = (prepare(args.target,args.job) if args.op=='prepare'
              else image(args.target,args.job,args.frame,args.mode))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    try:
        main()
    except (ValueError,KeyError,RuntimeError,OSError) as exc:
        sys.exit(f'evidence: {exc}')
