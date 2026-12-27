"""Make private roof review crops solely from the registered modeling split."""
import argparse
from collections import OrderedDict
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from core import P, load, req, save, sha, sites
from observations import geometry
from rtmodel import FACETS, digest, readmesh


BASE = P / 'revision2/takeover_r5/release/extracted'
HOME = Path(__file__).resolve().parent


def project(cameras, xyz):
    projected = np.einsum('cij,cpj->cpi', cameras['R'], xyz - cameras['C'][:, None, :])
    depths = projected[:, :, 2]
    uv = np.einsum('cij,cpj->cpi', cameras['K'], projected)
    return uv[:, :, :2] / depths[:, :, None], depths


def candidate_views(cameras, roof_verts):
    center = np.mean(roof_verts, axis=0)
    xyz = np.asarray(roof_verts, dtype=float)
    take = np.unique(np.r_[np.linspace(0,len(xyz)-1,min(128,len(xyz)),dtype=int), xyz.argmin(0), xyz.argmax(0)])
    uv, depths = project(cameras, xyz[take][None, :, :])
    x0, y0 = uv.min(1).T
    x1, y1 = uv.max(1).T
    height, width = cameras['shape'].T
    cam_vec = cameras['C'] - center
    dist = np.linalg.norm(cam_vec,axis=1)
    cam_vec = cam_vec/dist[:,None]
    gsds = dist / cameras['K'][:,0,0]
    full_w = np.maximum(1, x1-x0)
    full_h = np.maximum(1, y1-y0)
    px_width = np.maximum(0, np.minimum(x1,width-5)-np.maximum(x0,5))
    px_height = np.maximum(0, np.minimum(y1,height-5)-np.maximum(y0,5))
    in_frame = px_width * px_height / (full_w * full_h)
    active = (depths.min(1)>1)&(in_frame>=.48)&(cam_vec[:,2]>.21)&(np.minimum(px_width,px_height)>=14)
    score = (cam_vec[:,2]**.7)*(in_frame**1.35)/gsds
    order = [i for i in np.argsort(-score,kind='stable') if active[i]]
    if not order:
        return []
    picked = [order[0]]
    threshold = math.cos(math.radians(14))
    for i in order[1:]:
        if np.all(cam_vec[picked] @ cam_vec[i] < threshold):
            picked.append(i)
            if len(picked) == 2:
                break
    if len(picked) == 1 and len(order)>1:
        picked.append(max(order[1:], key=lambda i: score[i]*(1.0+6.0*(1.0-cam_vec[picked[0]]@cam_vec[i]))))
    if len(picked)>1:
        extra=[i for i in order if i not in picked and np.all(cam_vec[picked] @ cam_vec[i] < threshold)]
        if extra:
            picked.append(extra[0])
    return [(i,cam_vec[i].tolist(),float(gsds[i]),float(in_frame[i])) for i in picked]


class ModelingImages:
    def __init__(self):
        self.cache = OrderedDict()
        self.hashes = {}

    def get(self, camera):
        req(camera['role'] == 'modeling', 'sealed role')
        relatives = [p/'images'/camera['name'] for p in Path(camera['path']).parents[1:3]]
        matches = [p.resolve(strict=True) for p in relatives if p.is_file()]
        req(len(matches)==1, 'expected one registered modeling image: '+str(relatives))
        image_path = matches[0]
        req(image_path.name == camera['name'], 'renamed modeling image')
        if image_path not in self.cache:
            with Image.open(image_path) as im:
                info = np.array(im.convert('RGB'))
            req(info.shape[:2] == tuple(camera['shape']), 'unregistered image shape')
            self.cache[image_path]=info
            if image_path not in self.hashes:
                self.hashes[image_path]=sha(image_path)
            if len(self.cache)>12:
                self.cache.popitem(last=False)
        self.cache.move_to_end(image_path)
        return image_path,self.cache[image_path],self.hashes[image_path]


def crop(camera, mesh, regions, images, path):
    v, f = mesh
    uv, depths = project({k:np.asarray([camera[k]]) for k in ('R','C','K')}, v[None,:,:])
    req(depths[0,np.unique(f[regions])].min()>1, 'roof behind camera')
    uv = uv[0]
    photo_path, src, source_hash = images.get(camera)
    target = uv[f[regions].ravel()]
    lo = target.min(0)
    hi = target.max(0)
    pad = max(10, .12*max(hi-lo))
    x0,y0 = np.maximum(np.floor(lo-pad),0).astype(int)
    x1,y1 = np.minimum(np.ceil(hi+pad)+1,(src.shape[1],src.shape[0])).astype(int)
    raw = src[y0:y1,x0:x1,:]
    Image.fromarray(raw).save(path,compress_level=3)
    local = np.rint(uv-[x0,y0]).astype('i4')
    mask = np.zeros(raw.shape[:2], 'u1')
    for face in f[regions]:
        cv2.fillConvexPoly(mask,local[face],255)
    contour,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    overlay = raw.copy()
    cv2.drawContours(overlay,contour,-1,(34,230,226),1,cv2.LINE_AA)
    footprint = path.with_name(path.stem+'-outline.png')
    Image.fromarray(overlay).save(footprint,compress_level=3)
    return dict(camera=camera['name'], camera_seq=camera['sequence'], role=camera['role'],
                original=str(photo_path), photo_sha256=source_hash, crop_box=[x0,y0,x1,y1],
                width=int(x1-x0),height=int(y1-y0), crop_sha256=sha(path),
                crop=str(path.relative_to(HOME)), outline=str(footprint.relative_to(HOME)))


def contact(outfile, buildings, rect=(300,187), rows_per_page=6):
    for a in range(0,len(buildings),rows_per_page):
        rows = buildings[a:a+rows_per_page]
        panel = Image.new('RGB',(3*rect[0],len(rows)*(rect[1]+22)), '#1e272c')
        draw = ImageDraw.Draw(panel)
        for ri, row in enumerate(rows):
            for ci, view in enumerate(row['views']):
                x, y=ci*rect[0],ri*(rect[1]+22)
                with Image.open(HOME/view['outline']) as picture:
                    scale=min(rect[0]/picture.width, rect[1]/picture.height)
                    pic=picture.resize((max(1,int(picture.width*scale)),max(1,int(picture.height*scale))),Image.Resampling.LANCZOS if scale<=1 else Image.Resampling.NEAREST)
                    panel.paste(pic,(x+(rect[0]-pic.width)//2,y+20+(rect[1]-pic.height)//2))
                crop_gsd=float(view['gsd_approx_m'])
                draw.text((x+4,y+4),f"{row['id']}  view {ci+1}  {crop_gsd*100:.1f} cm/px  {view['width']}x{view['height']}",fill='#f3f9f8')
            if not row['views']:
                draw.text((5,ri*(rect[1]+22)+5),row['id']+'  NO REVIEWABLE ROOF VIEW',fill='#f3f9f8')
        panel.save(outfile.with_name(f'{outfile.stem}-{a//rows_per_page:02d}.jpg'),quality=87)


def process(site, output):
    rt = BASE/site/'stage2/rt'
    manifest = load(rt/'manifest.json')
    role_dict = manifest['roles']
    out = output/site
    out.mkdir(parents=True,exist_ok=True)
    building_objects = [row for row in manifest['objects'] if row['kind']=='building']
    if not building_objects:
        save(out/'review.json', dict(site=site, total=0, rows=[]))
        return
    cams = geometry(site)
    a = {key:np.asarray([c[key] for c in cams]) for key in ('R','C','K','shape')}
    faces = np.memmap(rt/'faces.bin',dtype=FACETS,mode='r')
    images = ModelingImages()
    rows=[]
    for obj in building_objects:
        entity = obj['id']
        v, f = readmesh(rt/obj['mesh'])
        req(digest(f)==obj['tri_sha256'] and digest(v)==obj['xyz_sha256'], entity+' input geometry')
        attrs = faces[obj['face_start']:obj['face_start']+obj['faces']]
        req(digest(attrs)==obj['face_labels_sha256'], entity+' input face attributes')
        roof = np.isin(attrs['role'], [role_dict.index(role) for role in ('roof','arch','skylight')])
        views=[]
        if roof.any():
            roof_verts = v[np.unique(f[roof])]
            for i, view_dir, gsd, coverage in candidate_views(a,roof_verts):
                rec=crop(cams[i],(v,f),roof,images,out/(entity+f'-{len(views)+1}.png'))
                rec.update(view_dir=view_dir,gsd_approx_m=gsd, projected_box_coverage=coverage)
                views.append(rec)
        if len(views)>1:
            separation=float(math.degrees(math.acos(np.clip(np.dot(views[0]['view_dir'],views[1]['view_dir']),-1,1))))
        else:
            separation=None
        rows.append(dict(id=entity, views=views, angle_deg=separation, triangle_sha256=obj['tri_sha256'],
                         vertex_sha256=obj['xyz_sha256'], labels_sha256=obj['face_labels_sha256'],
                         roof_faces=int(roof.sum()), roof_groups=np.unique(attrs['group'][roof]).tolist(),
                         skylight_groups=np.unique(attrs['group'][attrs['role']==role_dict.index('skylight')]).tolist(),
                         face_roles={role_dict[int(k)]:int(n) for k,n in zip(*np.unique(attrs['role'],return_counts=True))}))
        print(site,entity,len(views),None if separation is None else round(separation,1), flush=True)
    contact(out/'contact.jpg',rows)
    save(out/'review.json',dict(site=site,total=len(rows),manifest_sha256=sha(rt/'manifest.json'),rows=rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--sites',nargs='+',choices=list(sites),default=list(sites))
    parser.add_argument('--output',type=Path,default=HOME/'crops')
    args=parser.parse_args()
    req(args.output.resolve().is_relative_to(HOME),'crops must stay in the development workspace')
    cv2.setNumThreads(1)
    for site in args.sites:
        process(site,args.output.resolve())
