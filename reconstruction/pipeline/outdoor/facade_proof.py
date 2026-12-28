"""Measure visible facade evidence on delivered UV triangles. Read only registered model views."""
from pathlib import Path
import sys, re

import numpy as np
import pycolmap as pc
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scene_pipeline.calibration import checked_depth
from coreio import X, path_for, load, save, sha, fingerprint, log, require, stamp
from evidence_tools import local, frame, depth, Body
from view import raster, camera_xyz, norm, normals


def components(mesh):
    """Union adjacent coplanar, co-oriented walls. Disconnected planes stay separate."""
    tri = mesh.triangles
    n = mesh.face_normals
    wall = abs(n[:, 2]) <= .08
    area = mesh.area_faces
    left, right = mesh.face_adjacency.T
    keep = wall[left] & wall[right]
    keep &= (n[left] * n[right]).sum(1) >= 1 - 1.e-7
    keep &= np.abs(((tri[left, 0] - tri[right, 0]) * n[right]).sum(1)) < 2.e-4
    i, j = left[keep], right[keep]
    adj = coo_matrix((np.ones(len(i)), (i,j)), shape=(len(n),)*2)
    _, label = connected_components(adj, directed=False)
    keys = np.unique(label[wall])
    groups = [np.flatnonzero((label == x) & wall) for x in keys]
    groups.sort(key=lambda g: (-float(area[g].sum()), int(g.min())))
    ids = np.full(len(wall), -1, dtype=int)
    for ordinal, group in enumerate(groups):
        ids[group] = ordinal
    require(np.array_equal(ids >= 0, wall), 'missed facade')
    return ids, groups


def atlas_faces(uv, w, h):
    """Use the exact texture projection convention, excluding atlas gutters."""
    ids = np.flatnonzero(np.isfinite(uv).all((1, 2)))
    require(len(ids), 'no valid UV')
    v = np.ones((len(ids), 3, 3))
    v[:, :, :2] = uv[ids]
    index = raster(v, w, h, False)[1]
    ok = index >= 0
    index[ok] = ids[index[ok]]
    return index


def wall_coordinates(original, final):
    """Reattach a subdivided boundary to its exact source-chart vertices.

    panels.subdivide uses roof_tools.triangles, with 6-decimal UV keys.
    Resolve only exact keys already present on that chart. Never dilate the
    raster, invent a sample or change the final model.
    """
    old, new = original.color_uv, final.color_uv
    if np.array_equal(old,new,equal_nan=True):
        return new, 0.
    require(final.details.get('panels'), 'unexplained UV change')
    reference = {}
    for p in old.reshape(-1,2):
        if not np.isfinite(p).all():
            continue
        key = tuple(np.round(p,6))
        if key in reference:
            require(np.max(np.abs(reference[key]-p)) < 1.e-8, 'ambiguous UV key')
        reference[key] = p
    out = new.copy()
    for p in out.reshape(-1,2):
        if not np.isfinite(p).all():
            continue
        key = tuple(np.round(p,6))
        if key in reference and np.array_equal(p,np.asarray(key)):
            p[:] = reference[key]
    change = np.nanmax(np.abs(out-new))
    require(change <= 5.001e-7, 'changed source UV')
    return out, float(change)


def transfer_support(original, final, before, after, coords):
    """Use the original raster convention only for certified identical UV domains.

    zbuffer.c uses a tolerance in barycentric coordinates. Retriangulation can
    change a border texel even with identical polygons. Check geometric equality,
    planar UV-to-world transforms and the explicit raster tolerance beforehand.
    """
    if np.array_equal(before>=0, after>=0):
        return after
    import shapely as sh
    require(final.details.get('panels'), 'unexplained raster change')
    entries = []
    for a, body in ((original.color_uv,original), (coords,final)):
        faces = np.flatnonzero(np.isfinite(a).all((1,2)))
        poly = sh.polygons(a[faces])
        require(sh.is_valid(poly).all(), 'invalid UV polygon')
        entries.append((faces,poly,sh.STRtree(poly),body.tri[faces]))
    require(sh.equals(sh.union_all(entries[0][1]),sh.union_all(entries[1][1])), 'different UV domains')
    out = after.copy()
    for previous in [True,False]:
        mask = ((before>=0)&(after<0)) if previous else ((after>=0)&(before<0))
        y,x = np.where(mask)
        if not len(x):
            continue
        f = (before if previous else after)[y,x]
        src = original if previous else final
        dest, polygons, tree, other_tri = entries[int(previous)]
        uv = (original.color_uv if previous else coords)[f]
        point = sh.points(x+.5,y+.5)
        ix = tree.nearest(point)
        dist = sh.distance(point,polygons[ix])
        # At most two barycentric weights can be negative by up to 1e-8.
        allowed = np.linalg.norm(np.ptp(uv,axis=1),axis=1)*2.e-8
        require((dist <= allowed).all(), 'not a raster tolerance effect')
        def decode(uvmap, tri):
            a = np.concatenate([uvmap,np.ones((*uvmap.shape[:2],1))],axis=-1)
            b = np.linalg.solve(a,tri)
            return np.einsum('ij,ijk->ik',np.c_[x+.5,y+.5,np.ones(len(x))],b)
        old_xyz = decode(uv,src.tri[f])
        new_xyz = decode((coords if previous else original.color_uv)[dest[ix]],other_tri[ix])
        require(np.max(np.abs(old_xyz-new_xyz))<=1.e-5,'new wall moved')
        out[y,x] = dest[ix] if previous else -1
    return out


def samples(tri, area, which):
    """Deterministic stratified triangle samples. Weights in m² sum to each group's area."""
    density = min(25., 180000. / area[which].sum())
    count = np.maximum(1, np.ceil(area[which] * density).astype(int))
    face = np.repeat(which, count)
    local_index = np.arange(len(face)) - np.repeat(count.cumsum() - count, count)
    s = np.sqrt((local_index + .5) / np.repeat(count, count))
    t = ((local_index + .5) * .6180339887498949) % 1.
    weights = np.stack([1. - s, s * (1. - t), s * t], axis=1)
    xyz = np.einsum('ij,ijk->ik', weights, tri[face])
    return xyz, face, np.repeat(area[which] / count, count)


def support(xyz, normal, cam, surface, measured):
    R, t, center, K, w, h = cam
    require(surface.shape == measured.shape == (h,w), 'wrong depth grid')
    u, v, z = camera_xyz(xyz, cam).T
    dot = (norm(center - xyz) * normal).sum(1)
    good = (z > .05) & (u >= 1.) & (v >= 1.) & (u < w-1) & (v < h-1) & (dot >= .25)
    j = np.flatnonzero(good)
    y, x = v[j].astype(int), u[j].astype(int)
    front, depth0 = surface[y, x], measured[y, x]
    # Same bounded z-buffer error as the projection stage, independent MVS check.
    eps = np.clip(.15 + z[j] / K[0, 0] * 1.65 / dot[j], .16, .68)
    good[j] = (depth0 > 0) & (np.abs(depth0 - z[j]) <= .50) & (np.abs(front - z[j]) <= eps)
    return good


def separated(points, centers, ok):
    require(ok.shape == (len(points), len(centers)), 'frame dimensions')
    multi = np.zeros(len(points), bool)
    cs = np.cos(np.radians(15.))
    for k in range(len(centers)):
        for l in range(k):
            pick = np.flatnonzero(ok[:, k] & ok[:, l] & ~multi)
            if len(pick):
                a = norm(centers[k] - points[pick])
                b = norm(centers[l] - points[pick])
                multi[pick] = (a * b).sum(1) <= cs
    return multi


def validate_methods(index, source, method, views):
    require(source.shape == method.shape == index.shape, 'atlas grids')
    require(np.isin(method, [0,1,2]).all(), 'unknown fill code')
    direct = (method == 1)
    require(np.array_equal(source >= 0, direct), 'origin code mismatch')
    require((index[method != 0] >= 0).all(), 'padding counted as surface')
    require(np.bincount(source[direct], minlength=len(views)).tolist() == [v['chosen'] for v in views], 'unverified origin')


def relative_direction(n):
    deg = np.degrees(np.arctan2(n[0], n[1])) % 360.
    return dict(bearing=deg, direction=['北','东','南','西'][int((deg+45)//90) % 4])


def panel_images(folder, token, atlas, method, y, x):
    """Preserve the real atlas island shape, never include neighbouring padding."""
    h, w = np.ptp(y)+1, np.ptp(x)+1
    base = np.full((h,w,3), [246,247,248], np.uint8)
    p, q = y-y.min(), x-x.min()
    texture = base.copy()
    texture[p,q] = atlas[y,x]
    color = np.uint8([[159,167,179],[14,140,131],[226,152,57]])
    base[p,q] = color[method[y,x]]
    files = {}
    for key, data in [('source', base), ('rgb', texture)]:
        path = folder / f'{token}-{key}.png'
        im = Image.fromarray(data)
        im.thumbnail((780, 670), resample=Image.Resampling.LANCZOS if key=='rgb' else Image.Resampling.NEAREST)
        im.save(path)
        files[key] = path.name
    return files


def camera_bundle(root, records, decision):
    d = root / 'mvs'
    bounds = load(root/'geometry/extent.json')['bounds']
    origin = np.array(bounds)[[0,2]]
    source = load(root/'source.json')
    require(source['digest'] == fingerprint(source['files']) == decision['input_sha'], 'foreign flight')
    require(sha(root/'assembly/Scene.blend') == decision['coarse_sha'], 'coarse changed')
    train = {r['name']:r['sha256'] for r in source['files'] if r['role']=='model'}
    names = [r['name'] for r in records]
    require(len(names) == len(set(names)) and set(names) == set(decision['atlas_views']), 'atlas frames')
    require(set(names) <= set(train) and not set(names).intersection(decision['internal_review']), 'wrong photo role')
    dense = load(root/'dense_plan.json')
    require(dense['alignment'] == sha(root/'alignment.json') and dense['source'] == source['digest'], 'alignment drift')
    rec = pc.Reconstruction(d/'sparse')
    cams = {im.name: local(frame(im),origin) for im in rec.images.values() if im.has_pose}
    require(sorted(cams) == dense['images'], 'camera list')
    status = {k['name']:k for k in checked_depth(root)['frames']}
    for r in records:
        name = r['name']
        require(name in cams and r['input'] == train[name] and name == Path(name).name, 'changed camera')
        cam = cams[name]
        f = d/'stereo/depth_maps'/(name+'.geometric.bin')
        require(list(cam[-2:]) == r['undistorted'] == status[name]['size'], 'image dimensions')
        require(sha(f) == status[name]['z_sha'], 'depth changed')
        yield name, cam, depth(f)


def calculate(root, folder):
    agent = root/'agent'
    row = load(agent/'result.json')
    decision = load(agent/'decision.json')
    require(row['asset']['sha256'] == sha(agent/'Building.blend'), 'changed asset')
    require(row['decision_sha'] == sha(agent/'decision.json') and row['id'] == decision['id'], 'incorrect controller')
    if not decision.get('atlas_views'):
        return dict(subject=row['id'], status='no appearance', walls=[])
    original = Body.read(agent/'baking')
    final = Body.read(agent/'final')
    mesh = final.mesh()
    require(np.array_equal(original.atlas, final.atlas), 'texture changed after panel split')
    require(final.checks()['faces'] == row['asset']['faces'], 'wrong mesh')
    require(abs(mesh.area-original.mesh().area) <= 1.e-5*mesh.area, 'panel surface area changed')
    texture = load(agent/'baking/texture.json')
    w,h = texture['width'], texture['height']
    old = atlas_faces(original.color_uv, w,h)
    raw = atlas_faces(final.color_uv, w,h)
    coords, shift = wall_coordinates(original,final)
    idx = atlas_faces(coords,w,h)
    drift = dict(plus=int(((raw >= 0) & (old < 0)).sum()), minus=int(((raw < 0) & (old >= 0)).sum()), shift_uv=shift)
    log('raw UV edge delta, source key correction',drift)
    idx = transfer_support(original,final,old,idx,coords)
    old_sel = old >= 0
    require(old_sel.sum() == texture['area_texels'], 'initial coverage drift')
    require(np.array_equal(old_sel, idx>=0), 'UV coverage changed after panel split')
    old_wall = old_sel & (np.abs(normals(original.tri)[old, 2]) <= .08)
    labels, groups = components(mesh)
    require(groups, 'no facade')
    face_groups = np.where(idx >= 0, labels[idx], -1)
    require(np.array_equal(face_groups>=0,old_wall), 'wall mask changed')
    with np.load(agent/'baking/atlas_source.npz') as data:
        method, source = data['method'], data['source']
    records = texture['views']
    validate_methods(idx,source,method,records)
    wall = face_groups >= 0
    require(wall.sum() == texture['walls']['total'], 'wrong denominator')
    require(np.isclose(np.mean(method[wall]==1), texture['walls']['direct'], atol=1.e-12), 'direct drift')
    xyz, faces, weight = samples(final.tri, mesh.area_faces, np.flatnonzero(labels>=0))
    which = labels[faces]
    observations = np.zeros((len(xyz),len(records)),bool)
    centers = []
    # The sign of a planar face's centre-to-camera normal product is constant on that face.
    for i, (name, cam, D) in enumerate(camera_bundle(root, records, decision)):
        centers.append(cam[2])
        ids = np.unique(idx[(source==i) & wall])
        if len(ids):
            cosine = ((cam[2]-final.tri[ids,0])*mesh.face_normals[ids]).sum(1)
            require(np.all(cosine > 0), 'back-facing direct texture')
        z = raster(camera_xyz(final.tri, cam), cam[-2],cam[-1])[0]
        observations[:,i] = support(xyz, mesh.face_normals[faces],cam,z,D)
    multi = separated(xyz,np.array(centers),observations)
    single = observations.any(1)
    require((~multi|single).all(),'inconsistent views')
    result = []
    for i, group in enumerate(groups):
        token = 'W%03d' % (i+1)
        area = mesh.area_faces[group].sum()
        mask = which == i
        require(np.isclose(weight[mask].sum(), area), 'incorrect area sampling')
        counts = weight[mask] @ observations[mask]
        y,x = np.where(face_groups==i)
        m = method[y,x]
        dirs = (mesh.face_normals[group]*mesh.area_faces[group,None]).sum(0)/area
        parts = np.bincount(m, minlength=3)
        chosen = np.bincount(source[y[m==1],x[m==1]], minlength=len(records))
        paths = panel_images(folder,token,final.atlas,method,y,x) if i < 8 and len(x)>0 else {}
        result.append(dict(id=token, normal=dirs, **relative_direction(dirs), area_m2=float(area), triangles=group.tolist(),
            texels=len(m), fraction=(parts/len(m)).tolist() if len(m) else None, by_method=parts, chosen=chosen,
            photo_count=int((chosen>0).sum()), images=paths, samples=int(mask.sum()),
            support_area=counts, any_depth=weight[mask&single].sum()/area, distinct=weight[mask&multi].sum()/area))
    require(sum(x['texels'] for x in result)==int(wall.sum()),'missing UV group')
    require(sum(int(r['by_method'][1]) for r in result)==sum(int(r['chosen'].sum())for r in result),'source counts')
    return dict(subject=row['id'], status='checked', model=row['model'], building=row['asset']['sha256'],
                walls=result, cameras=[r['name'] for r in records], texture=texture['walls'], total_area=float(weight.sum()),
                geometry=dict(samples=len(multi), any_depth=weight[single].sum()/weight.sum(), distinct=weight[multi].sum()/weight.sum()),
                raw_uv=drift, basis={str(p):sha(root/p) for p in ['alignment.json','source.json','geometry/extent.json','depth.json',
                         'agent/baking/atlas_source.npz','agent/baking/texture.json','agent/baking/mesh.npz','agent/final/mesh.npz',
                         'agent/decision.json','agent/result.json']}, methods=['unreliable','direct','neighbour'])


def run(site,batch,key):
    root = path_for(site,batch)
    require(re.fullmatch(r'[a-zA-Z0-9_-]+',key),'unsafe check key')
    folder = X/'checks'/site/key
    folder.mkdir(parents=True,exist_ok=False)
    result = calculate(root,folder)
    result.update(site=site,batch=batch,time=stamp(),code=sha(__file__),protocol=sha(X/'WALL_EVIDENCE.md'))
    save(folder/'walls.json',result)
    for r in result['walls'][:8]:
        log(site,r['id'],r['direction'],round(r['area_m2'],2),r['texels'],
            round(100*r['fraction'][1],3) if r['fraction'] else '-',r['photo_count'],round(100*r['distinct'],1))


if __name__=='__main__':
    run(*sys.argv[1:])
