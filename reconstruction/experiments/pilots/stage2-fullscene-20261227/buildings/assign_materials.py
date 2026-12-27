"""Bind reviewed modeling-photo evidence to the unchanged building face ledger."""
import argparse
from collections import Counter
from itertools import combinations
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from core import load, req, save, sha, sites
from crop_roofs import BASE, HOME, project
from observations import depth, geometry
from rtmodel import FACETS, digest, readmesh, stats_of_area


def parts(cams, view, tri, method):
    camera=cams[view['camera_seq']]
    req(camera['name']==view['camera'] and camera['role']=='modeling','role or camera sequence changed')
    # Include each corner inset from triangle edges and appraise the face centre.
    xyz = (np.array([[1/3]*3,[.74,.13,.13],[.13,.74,.13],[.13,.13,.74],
                    [.46,.46,.08],[.46,.08,.46],[.08,.46,.46]]) @ tri).reshape(-1,3)
    uv, zz = project({k:np.asarray([camera[k]]) for k in ('R','C','K')},xyz[None,:,:])
    x,y=np.rint(uv[0].T).astype(int)
    left,top,right,bottom=view['crop_box']
    take=(x>=left+2)&(x<right-2)&(y>=top+2)&(y<bottom-2)&(zz[0]>1.)
    support=np.zeros(len(x),dtype=bool)
    if take.any():
        dx,dy=x[take],y[take]
        D=depth(camera)
        observed=D[dy,dx]
        agree=np.isfinite(observed)&(observed>1.)&(np.abs(observed-zz[0,take])<=.35)
        if method=='coated_panel':
            # The reviewer supplied the panel identification. Colour is used only
            # to localize it within verified geometry, excluding blue glazing etc.
            img=cv2.cvtColor(np.asarray(Image.open(HOME/view['crop']).convert('RGB')),cv2.COLOR_RGB2HSV)
            h,s,b=img[dy-top,dx-left].T
            agree &= (h>=15)&(h<=45)&(s>=62)&(b>=55)
        support[take]=agree
    return support.reshape(-1,7)


def coherent_panel_votes(views, cams, triangles):
    # For large triangles, test a denser near-boundary stencil so a handful of
    # interior samples cannot recolour a triangle that crosses a material seam.
    dense=np.asarray([[a,b,1-a-b] for a in np.linspace(.025,.925,13)
                      for b in np.linspace(.025,.925,13) if a+b<.98])
    xyz=(dense@triangles).reshape(-1,3)
    results=[]
    for r in views:
        c=cams[r['camera_seq']]
        uv,zz=project({k:np.asarray([c[k]]) for k in ('R','C','K')},xyz[None])
        x,y=np.rint(uv[0].T).astype(int)
        left,top,right,bottom=r['crop_box']
        visible=(x>=left+2)&(x<right-2)&(y>=top+2)&(y<bottom-2)&(zz[0]>1.)
        accepted=np.zeros(len(x),dtype=bool)
        raster=cv2.cvtColor(np.asarray(Image.open(HOME/r['crop']).convert('RGB')),cv2.COLOR_RGB2HSV)
        h,s,b=raster[y[visible]-top,x[visible]-left].T
        accepted[visible]=(h>=15)&(h<=45)&(s>=62)&(b>=55)
        n=visible.reshape(-1,len(dense)).sum(1)
        k=accepted.reshape(-1,len(dense)).sum(1)
        results.append((n>=len(dense)*.90)&(k>=n*.94))
    return results


def large_connected_panels(v, f, area_min_m2):
    if not len(f):
        return np.zeros(0,dtype=bool)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a=np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    order=np.lexsort(a.T)
    equal=np.all(a[order][1:]==a[order][:-1],axis=1)
    i,j=order[:-1][equal]%len(f),order[1:][equal]%len(f)
    graph=coo_matrix((np.ones(len(i)),(i,j)),shape=(len(f),len(f))).tocsr()
    n,group=connected_components(graph,directed=False)
    area=stats_of_area(v,f)
    grouped=np.bincount(group,weights=area,minlength=n)
    return grouped[group]>=area_min_m2


def render_evidence(camera, view, v,f, selected, out):
    req(sha(HOME/view['crop'])==view['crop_sha256'],'crop image checksum mismatch')
    photo=np.asarray(Image.open(HOME/view['crop']).convert('RGB')).copy()
    uv,_=project({k:np.asarray([camera[k]]) for k in ('R','C','K')},v[None,:,:])
    q=np.rint(uv[0]-np.asarray(view['crop_box'][:2])).astype('i4')
    mask=np.zeros(photo.shape[:2],'u1')
    for t in f[selected]:
        cv2.fillConvexPoly(mask,q[t],255)
    # Keep physical texture visible under the flat cyan review overlay.
    revised = photo.copy()
    c=np.array([15,202,207])
    revised[mask>0]=np.rint(.65*revised[mask>0]+.35*c).astype('u1')
    a=Image.fromarray(photo); b=Image.fromarray(revised)
    a.thumbnail((550,485)); b.thumbnail((550,485))
    panel=Image.new('RGB',(a.width+b.width,a.height+24),'#18262a')
    draw=ImageDraw.Draw(panel)
    draw.text((7,5),'Calibrated modeling photo',fill='white')
    draw.text((a.width+7,5),'Cyan: selected roof faces',fill='white')
    panel.paste(a,(0,24)); panel.paste(b,(a.width,24))
    panel.save(out,quality=93)


def fit_site(site, site_notes, output):
    site_out=output/site
    site_out.mkdir(parents=True,exist_ok=True)
    crop=load(HOME/'crops'/site/'review.json')
    root=BASE/site/'stage2/rt'
    md=load(root/'manifest.json')
    req(not crop['rows'] or crop['manifest_sha256']==sha(root/'manifest.json'),'different baseline manifest')
    objs={a['id']:a for a in md['objects'] if a['kind']=='building'}
    req(set(objs)=={r['id'] for r in crop['rows']},'changed fixed building denominator')
    req(set(site_notes)<=set(objs),'unknown review object')
    bank=np.memmap(root/'faces.bin',dtype=FACETS,mode='r')
    cs=geometry(site) if site_notes else []
    result=[]
    for row in crop['rows']:
        obj=objs[row['id']]
        head=dict(id=row['id'],status='unknown',views_available=len(row['views']),
                  reason='no material classification in this pass',geometry_source_unchanged=True)
        note=site_notes.get(row['id'])
        if note is None:
            result.append(head)
            continue
        views=[row['views'][int(i)-1] for i in note['views']]
        for view in views:
            req(view['role']=='modeling' and sha(HOME/view['crop'])==view['crop_sha256'],'invalid crop')
        head.update(category=note['category'],reason=note['reason'],
                    status='annotated_unresolved',evidence=views)
        result.append(head)
        if note['disposition']!='try':
            head.update(skylight_existing_groups=len(row['skylight_groups']))
            continue
        v,f=readmesh(root/obj['mesh'])
        labels=bank[obj['face_start']:obj['face_start']+obj['faces']]
        req(digest(v)==row['vertex_sha256'] and digest(f)==row['triangle_sha256']
            and digest(labels)==row['labels_sha256'],'baseline face ledger changed')
        ids=np.flatnonzero(np.isin(labels['role'],[md['roles'].index('roof'),md['roles'].index('arch')]))
        t=v[f[ids]].astype(float)
        matches=[parts(cs,b,t,note['method']) for b in views]
        best=np.zeros(len(ids),dtype=np.int64)
        coarse=stats_of_area(v,f[ids])>=1.0
        dense=coherent_panel_votes(views,cs,t[coarse]) if note['method']=='coated_panel' and coarse.any() else None
        angles=[]
        for a,b in combinations(range(len(views)),2):
            angle=math.degrees(math.acos(np.clip(np.dot(views[a]['view_dir'],views[b]['view_dir']),-1,1)))
            if angle<8.:
                continue
            angles.append(angle)
            pair=(matches[a]&matches[b]).sum(axis=1)
            if dense is not None:
                pair[coarse] *= dense[a]&dense[b]
            np.maximum(best,pair,out=best)
        mask=best>=5
        if note['method']=='main_tile':
            # Strong multi-view area support is required per planar roof region
            # before propagating the tile class to the contiguous reviewed region.
            area=stats_of_area(v,f[ids])
            region=labels['group'][ids]
            pool=[]
            for k in np.unique(region):
                g=region==k
                if np.sum(area[g][mask[g]])>=.42*np.sum(area[g]):
                    pool.append(int(k))
            mask=np.isin(region,pool)
        selected=ids[mask]
        if note['method']=='coated_panel':
            selected=selected[large_connected_panels(v,f[selected],2.0)]

        head.update(evaluated_roof_faces=len(ids),faces_with_5_of_7_shared_support=int((best>=5).sum()),
                    view_pairs_at_least_8_deg=len(angles),max_pair_separation_deg=max(angles,default=0),
                    policy=note['method'], selected_faces=len(selected))
        if not len(selected):
            head.update(status='reverted_to_proxy',fallback_reason='insufficient agreeing projected sampling or viewpoint diversity')
            continue
        head.update(status='evidence_backed_candidate',material=note['category'],baseline_wall_material=obj['material'],
                    baseline_wall_status='engineering proxy carried forward',
                    world_vertex_sha256=digest(v),polygon_index_sha256=digest(f),
                    face_labels_sha256=digest(labels),face_indices=selected.tolist(),
                    areas_m2=dict(assigned=float(stats_of_area(v,f[selected]).sum()),roof_surface=float(stats_of_area(v,f[ids]).sum())),
                    safety_note='Geometric labels and indices unchanged. Material class is interpreted from imagery. Radio constants are engineering proxies.')
        view=views[0]
        render_evidence(cs[view['camera_seq']],view,v,f,selected,site_out/(row['id']+'-assignment.jpg'))
    counts=Counter(rec['status'] for rec in result)
    classes=Counter(rec['material'] for rec in result if 'material' in rec)
    save(site_out/'receipt.json',dict(site=site,source_manifest_sha256=sha(root/'manifest.json'),
        fixed_denominator=len(result),counts=dict(counts),material_buildings=dict(classes),
        note='Deterministic application of positive modeling-photo review. No blind test imagery. Unknowns retain baseline proxy.',
        crop_manifest_sha256=sha(HOME/'crops'/site/'review.json'),rows=result))
    print(site, dict(counts), dict(classes), flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HOME/'materials')
    parser.add_argument('--sites', nargs='+', choices=list(sites), default=list(sites))
    args=parser.parse_args()
    notes=load(HOME/'observations.json')
    cv2.setNumThreads(1)
    for site in args.sites:
        fit_site(site,notes.get(site,{}),args.output)
