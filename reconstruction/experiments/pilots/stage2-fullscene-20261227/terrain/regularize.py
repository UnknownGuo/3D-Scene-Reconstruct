"""Guarded terrain regularization, starting from the frozen half-metre surface."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay
from exchange import MAT, EV, read

CELL = 0.5
MAX_VERTICAL_CHANGE = 0.025
PROTECTED_GROUPS = (2, 3, 5, 6, 7, 9, 12, 14, 15)
DRY_COVER = [MAT.index(n) for n in ('soil_dry', 'soil_wet', 'grass', 'crop')]
WATER = MAT.index('water')
ROAD = MAT.index('asphalt')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def xy_cross(points):
    u = points[:, 1] - points[:, 0]
    v = points[:, 2] - points[:, 0]
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def protected_cells(groups, origin, entities):
    locked = np.isin(groups, PROTECTED_GROUPS)
    dims = np.array(locked.shape[::-1])
    for entity in entities.values():
        if entity['kind'] == 'terrain':
            continue
        low, high = np.asarray(entity['bbox_m'])[:, :2] - origin
        i, j = np.clip(np.floor((low - 1.) / CELL).astype(int), 0, dims)
        x, y = np.clip(np.ceil((high + 1.) / CELL).astype(int), 0, dims)
        locked[j:y, i:x] = True
    return locked


def touching_vertices(cells):
    height, width = cells.shape
    out = np.zeros((height + 1, width + 1), bool)
    for y, x in ((0, 0), (0, 1), (1, 0), (1, 1)):
        out[y:y+height, x:x+width] |= cells
    return out


def remove_specks(mat, locked):
    result = mat.copy()
    structure = ndimage.generate_binary_structure(2, 1)
    height, width = mat.shape
    changed_components = 0
    for material in DRY_COVER:
        labels, count = ndimage.label(mat == material, structure)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        small = (sizes[labels] <= 4) & (labels != 0)
        ids = np.argwhere(small)
        if not len(ids):
            continue
        order = np.argsort(labels[tuple(ids.T)], kind='stable')
        ids = ids[order]
        group = labels[tuple(ids.T)]
        for pixels in np.split(ids, np.flatnonzero(group[1:] != group[:-1]) + 1):
            yy, xx = pixels.T
            if locked[yy, xx].any() or min(yy.min(), xx.min(), height-1-yy.max(), width-1-xx.max()) == 0:
                continue
            around = {int(mat[y+dy, x+dx]) for y, x in pixels
                      for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))}
            around.discard(material)
            if len(around) == 1 and next(iter(around)) in DRY_COVER + [ROAD]:
                result[yy, xx] = next(iter(around))
                changed_components += 1
    return result, changed_components


def vector_edges(mask):
    y, x = np.nonzero(mask[:, :-1] != mask[:, 1:])
    vertical = np.stack((np.c_[y, x+1], np.c_[y+1, x+1]), axis=1)
    y, x = np.nonzero(mask[:-1] != mask[1:])
    horizontal = np.stack((np.c_[y+1, x], np.c_[y+1, x+1]), axis=1)
    return np.concatenate((vertical, horizontal))


def degree_for(edges, shape):
    ends = np.ravel_multi_index(tuple(edges.reshape(-1, 2).T), shape)
    return np.bincount(ends, minlength=np.prod(shape)).reshape(shape)


def vector_shift(edges, blocked, other_degree):
    shape = blocked.shape
    degree = degree_for(edges, shape)
    end, peer = (np.ravel_multi_index(tuple(a.T), shape) for a in edges.transpose(1, 0, 2))
    points = np.unique(np.r_[end, peer])
    coords = np.array(np.unravel_index(points, shape)).T.astype(float)
    first, second = np.searchsorted(points, [end, peer])
    ok = (degree.ravel()[points] == 2) & ~blocked.ravel()[points] & (other_degree.ravel()[points] == 0)
    altered = coords.copy()
    for _ in range(2):
        acc = np.zeros_like(coords)
        np.add.at(acc, first, altered[second] - altered[first])
        np.add.at(acc, second, altered[first] - altered[second])
        altered[ok] += .25 * acc[ok]
        altered = coords + np.clip(altered - coords, -.195, .195)
    delta = (altered - coords)[:, ::-1] * CELL
    def rough(p):
        work = np.zeros_like(coords)
        np.add.at(work, first, p[second] - p[first])
        np.add.at(work, second, p[first] - p[second])
        return float(np.linalg.norm(work[ok], axis=1).sum() * CELL)
    stat = {'segments': len(edges), 'moved_vertices': int((delta != 0).any(axis=1).sum()),
            'eligible_vertices': int(ok.sum()), 'turning_proxy_before_m': rough(coords),
            'turning_proxy_after_m': rough(altered)}
    return points, delta, stat


def tile_template(size):
    p = np.arange(size + 1)
    point = np.r_[np.c_[p, p*0], np.c_[p[1:]*0+size, p[1:]],
                  np.c_[p[-2::-1], p[-2::-1]*0+size], np.c_[p[-2:0:-1]*0, p[-2:0:-1]]]
    tri = Delaunay(point).simplices
    if len(tri) != 4*size - 2 or not (xy_cross(point[tri]) > 0).all():
        raise ValueError('Incomplete rectangle triangulation')
    counts = np.unique(np.sort(np.stack((tri, np.roll(tri, -1, axis=1)), axis=-1), axis=-1).reshape(-1,2), axis=0, return_counts=True)
    if {tuple(a) for a in counts[0][counts[1] == 1]} != {tuple(sorted((i, (i+1) % len(point)))) for i in range(len(point))}:
        raise ValueError('Missing boundary constraints')
    return point, tri


def adaptive_tiles(grid, node_z, labels, invalid):
    occupied = invalid.copy()
    face_sets, label_sets, blocks = [], [], []
    height, width = invalid.shape
    for size in (32, 16, 8, 4):
        rows, cols = height//size, width//size
        if not rows or not cols:
            continue
        def by_block(a):
            return a[:rows*size,:cols*size].reshape(rows, size, cols, size)
        bad = by_block(occupied).any(axis=(1, 3))
        for label in labels:
            bad |= (by_block(label) != label[:rows*size:size, :cols*size:size][:,None,:,None]).any(axis=(1,3))
        by, bx = np.nonzero(~bad)
        points, triangles = tile_template(size)
        offsets = np.arange(size + 1)
        for i in range(0, len(bx), 256):
            x, y = bx[i:i+256]*size, by[i:i+256]*size
            h = node_z[y[:,None,None] + offsets[None,:,None], x[:,None,None] + offsets[None,None,:]]
            # At every old and new vertex the same reference plane bounds each triangle by half the budget.
            # Affine interpolation then bounds the height difference at every XY inside the tile.
            z0 = h[:, :1,:1]
            fit = z0 + (h[:, :1,-1:] - z0) * offsets[None,None,:]/size + (h[:, -1:,:1] - z0) * offsets[None,:,None]/size
            error = np.abs(h - fit).max(axis=(1,2))
            good = error <= MAX_VERTICAL_CHANGE/2
            x, y, error = x[good], y[good], error[good]
            if not len(x):
                continue
            ids = grid[y[:,None]+points[None,:,1], x[:,None]+points[None,:,0]]
            face_sets.append(ids[:,triangles].reshape(-1,3))
            output_labels = np.column_stack([a[y,x] for a in labels])
            output_labels[(output_labels[:,1] == 0) & (error > 1.e-6),1] = 1
            label_sets.append(np.repeat(output_labels, len(triangles), axis=0))
            blocks.extend(zip(y.tolist(), x.tolist(), [size]*len(x), error.tolist()))
            occupied[y[:,None,None]+offsets[None,:-1,None], x[:,None,None]+offsets[None,None,:-1]] = True
    return occupied & ~invalid, face_sets, label_sets, blocks


def check_edges(v, f, bounds):
    n = len(v)
    keys = np.empty((len(f), 3), np.uint64)
    area = 0.
    for start in range(0,len(f),200000):
        sl = slice(start, start+200000)
        t = f[sl]
        if (t == np.roll(t, -1, axis=1)).any():
            raise ValueError('Repeated face vertex')
        points = v[t].astype(np.float64)
        cross = np.cross(points[:,1]-points[:,0], points[:,2]-points[:,0])
        if (cross[:,2] < -1e-7).any() or (np.linalg.norm(cross,axis=1) <= 1e-10).any():
            raise ValueError(('Inverted or collapsed terrain',cross[:,2].min(), np.linalg.norm(cross,axis=1).min(), points[(cross[:,2]<-1e-7)|(np.linalg.norm(cross,axis=1)<=1e-10)][:4].tolist()))
        area += float(cross[:,2].sum()/2)
        for i in range(3):
            a,b = t[:,i],t[:,(i+1)%3]
            keys[sl,i] = (np.minimum(a,b).astype(np.uint64)*n + np.maximum(a,b))*2 + (a<b)
    seq = keys.ravel()
    seq.sort()
    if (seq[1:] == seq[:-1]).any():
        raise ValueError('Repeated oriented edge')
    pairs = (seq[1:] >> 1) == (seq[:-1] >> 1)
    bd = seq[~np.r_[pairs,False] & ~np.r_[False,pairs]] >> 1
    a,b = v[bd//n],v[bd%n]
    x,y,xx,yy = bounds
    on_outer = np.zeros(len(a),bool)
    for i,value in ((0,x),(0,xx),(1,y),(1,yy)):
        on_outer |= (a[:,i] == value) & (b[:,i] == value)
    euler = n - (len(seq)-int(pairs.sum())) + len(f)
    perimeter = float(np.linalg.norm(a[:,:2]-b[:,:2],axis=1).sum())
    if not on_outer.all() or euler != 1 or abs(area - (xx-x)*(yy-y)) > 1e-4 or abs(perimeter - 2*((xx-x)+(yy-y))) > 1e-4:
        raise ValueError(('Invalid terrain sheet', on_outer.sum(), len(a), euler, area, perimeter))
    return {'boundary_edges':len(bd),'internal_open_edges':0,'non_manifold_edges':0,'euler':euler,'area_xy_m2':area}


def run(source, sample_path, manifest_path, output):
    if output.exists():
        raise FileExistsError(output)
    md = json.loads(manifest_path.read_text())
    data = read(source, coded=True)
    source_hash = sha(source)
    if source_hash != md['entities']['Terrain']['source_hash']:
        raise ValueError('Source differs from the frozen manifest')
    with np.load(sample_path, allow_pickle=False) as s:
        if str(s['terrain_sha']) != source_hash or s['step'] != CELL:
            raise ValueError('Mismatched grid')
        bounds, mats, groups = s['bounds'],s['m'],s['g']
    orig = bounds[:2]
    height,width = mats.shape
    shape = (height+1,width+1)
    v, f = data['v'],data['f']
    ij = np.rint((v[:,:2]-orig)/CELL).astype(np.int32)
    if not np.array_equal(ij*CELL+orig,v[:,:2]):
        raise ValueError('Source is not a half-metre mesh')
    flat = np.ravel_multi_index(tuple(ij[:,::-1].T),shape)
    grid = np.zeros(np.prod(shape), np.int32)
    grid[flat] = np.arange(len(v),dtype=np.int32)
    grid = grid.reshape(shape)
    mult = np.bincount(flat,minlength=grid.size).reshape(shape)
    if mult.min() != 1:
        raise ValueError('Unexpected missing lattice vertex')
    hard = np.zeros(grid.size,bool)
    labels = {name:data[name].copy() for name in ('mat','evidence','groups')}
    dry_risers = f[labels['groups']==10]
    hard[flat[dry_risers].ravel()] = True
    hard = hard.reshape(shape)
    cell_index = np.full(len(f),-1,np.int32)
    for begin in range(0,len(f),200000):
        sl = slice(begin,begin+200000)
        corners = ij[f[sl]]
        top = xy_cross(corners) > 0
        xy = corners[top].min(axis=1)
        if not (corners[top].max(axis=1)-xy == 1).all():
            raise ValueError('Non-cell projected triangle')
        cell_index[sl][top] = xy[:,1]*width+xy[:,0]
    is_top = cell_index >= 0
    cells = cell_index[is_top]
    if not (np.bincount(cells,minlength=mats.size)==2).all():
        raise ValueError('Grid does not have two upward triangles per cell')
    if not (np.array_equal(labels['mat'][is_top],mats.ravel()[cells]) and
            np.array_equal(labels['groups'][is_top],groups.ravel()[cells])):
        raise ValueError('Sample attributes disagree with mesh')

    protected = protected_cells(groups,orig,md['entities'])
    guard = touching_vertices(protected) | ndimage.binary_dilation(hard,iterations=2)
    guard[[0,-1],:] = guard[:,[0,-1]] = True
    land, cleaned = remove_specks(mats,protected)
    water_edges = vector_edges(mats==WATER)
    road_edges = vector_edges(land==ROAD)
    w_points,w_delta,w_stats = vector_shift(water_edges,guard,degree_for(road_edges,shape))
    r_points,r_delta,r_stats = vector_shift(road_edges,guard | ndimage.binary_dilation(mult>1),degree_for(water_edges,shape))
    delta = np.zeros((grid.size,2),np.float32)
    delta[w_points] = w_delta
    delta[r_points] = r_delta

    z = v[grid,2]
    neighbors = ndimage.maximum_filter(z,size=3)-ndimage.minimum_filter(z,size=3)
    z_ok = ~guard & ~ndimage.binary_dilation((mult>1) | touching_vertices(mats==WATER),iterations=2)
    z_ok &= neighbors < .24
    z_ok &= ~((degree_for(water_edges,shape) + degree_for(road_edges,shape)) > 0)
    smooth = ndimage.convolve(z,np.array([[0,.25,0],[.25,0,.25],[0,.25,0]]))
    shift_z = np.where(z_ok,np.clip(.35*(smooth-z),-MAX_VERTICAL_CHANGE,MAX_VERTICAL_CHANGE),0.)
    shift_z[np.abs(shift_z)<.001] = 0.
    changed_xy = (delta!=0).any(axis=1).reshape(shape)
    changed_z = shift_z!=0
    changed_z_values = np.abs(shift_z[changed_z])
    v_new = v.copy()
    v_new[:,:2] += delta[flat]
    v_new[:,2] += shift_z.ravel()[flat]
    if not np.array_equal(v_new[guard.ravel()[flat]],v[guard.ravel()[flat]]):
        raise ValueError('Guarded vertices changed')

    grid_ev = np.zeros(mats.size,np.uint8)
    np.maximum.at(grid_ev,cells,labels['evidence'][is_top])
    inconsistent = np.zeros(mats.size,bool)
    np.logical_or.at(inconsistent,cells,labels['evidence'][is_top]!=grid_ev[cells])
    altered_mat = land.ravel()[cells]!=labels['mat'][is_top]
    labels['mat'][is_top] = land.ravel()[cells]
    moved = (changed_xy | changed_z).ravel()[flat]
    altered_faces = moved[f].any(axis=1)
    altered_faces[is_top] |= altered_mat
    downgraded = altered_faces & (labels['evidence']==0)
    labels['evidence'][downgraded] = 1
    changed_nodes = changed_xy | changed_z | (mult>1) | guard
    invalid = protected | inconsistent.reshape(mats.shape)
    for dy,dx in ((0,0),(0,1),(1,0),(1,1)):
        invalid |= changed_nodes[dy:dy+height,dx:dx+width]
    removed, tiles, tile_labels, blocks = adaptive_tiles(
        grid,v_new[grid,2],(land,grid_ev.reshape(mats.shape),groups),invalid)
    drop = np.zeros(len(f),bool)
    drop[is_top] = removed.ravel()[cells]
    tile_inferred_from_observed = sum(
        size*size*2 for y,x,size,error in blocks if grid_ev.reshape(mats.shape)[y,x] == 0 and error > 1.e-6)
    protected_faces = np.zeros(len(f),bool)
    protected_faces[is_top] = protected.ravel()[cells]
    if (drop[protected_faces] | altered_faces[protected_faces]).any():
        raise ValueError('Protected top face was replaced, moved, or relabelled')
    f_new = np.concatenate([f[~drop],*tiles])
    cols = ('mat','evidence','groups')
    label_new = {name:np.concatenate([labels[name][~drop],*(q[:,i].astype(labels[name].dtype) for q in tile_labels)]) for i,name in enumerate(cols)}
    used = np.zeros(len(v),bool)
    used[f_new] = True
    compact = np.cumsum(used,dtype=np.int32)-1
    f_new = compact[f_new]
    v_new = v_new[used]
    for begin in range(0,len(dry_risers),200000):
        seg=dry_risers[begin:begin+200000]
        if not np.array_equal(v_new[compact[seg]],v[seg]):
            raise ValueError('Dry riser changed')
    topology = check_edges(v_new.astype(np.float32), f_new, bounds)
    output.mkdir(parents=True)
    candidate = output/'Terrain.npz'
    with np.load(source,allow_pickle=False) as frozen:
        head = json.loads(str(frozen['header']))
    head['meta']['stage2_candidate'] = {'source_sha256': source_hash,
        'method': 'guarded vector smoothing and constrained Delaunay tiles',
        'vertical_budget_m': MAX_VERTICAL_CHANGE, 'validation':'engineering_candidate'}
    with candidate.open('wb') as file:
        np.savez(file,header=json.dumps(head,ensure_ascii=False),v=v_new,f=f_new,
                 transform=data['transform'],**label_new)
    np.savez_compressed(output/'review.npz',bounds=bounds,blocks=np.asarray(blocks).reshape(-1,4),
                        before=mats,after=land,water_edges=water_edges,road_edges=road_edges,
                        delta=delta.reshape(shape+(2,)))
    rough = (smooth-z)
    z_new = z + shift_z
    z_new_rough = ndimage.convolve(z_new,np.array([[0,.25,0],[.25,0,.25],[0,.25,0]]))-z_new
    report = dict(
        site=md['site'], source_sha256=source_hash, candidate_sha256=sha(candidate),
        faces_before=len(f),faces_after=len(f_new),vertices_before=len(v),vertices_after=len(v_new),
        flat_tiles=len(blocks),flat_tile_area_m2=float(removed.sum()*CELL**2),
        height_only_delta_bound_m=round(max(float(np.max(changed_z_values,initial=0.)),
                                             max((b[-1]*2 for b in blocks),default=0.)),7),
        max_z_smoothing_m=float(np.max(changed_z_values,initial=0.)),
        vertical_smooth_vertices=len(changed_z_values),
        smooth_mean_laplacian_before_m=float(np.mean(np.abs(rough[changed_z]))) if changed_z.any() else 0.,
        smooth_mean_laplacian_after_m=float(np.mean(np.abs(z_new_rough[changed_z]))) if changed_z.any() else 0.,
        shoreline=w_stats,road=r_stats,stray_material_components=cleaned,
        material_changed_cells=int((land!=mats).sum()),
        protected_cells=int(protected.sum()),protected_top_faces_exact=int(protected_faces.sum()),protected_entities=len(md['entities'])-1,
        dry_riser_faces_exact=len(dry_risers),observed_faces_relabelled_inferred=int(downgraded.sum()),
        observed_input_faces_retriangulated_as_inferred=int(tile_inferred_from_observed),
        source_labels=list(EV), **topology)
    write_json(output/'audit.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('terrain',type=Path)
    cli.add_argument('sample',type=Path)
    cli.add_argument('manifest',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    run(args.terrain,args.sample,args.manifest,args.out)
