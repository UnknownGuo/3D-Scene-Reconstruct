"""Geometry, class and ownership are orthogonal. Nothing here is edit authority."""
import argparse
from pathlib import Path
import numpy as np

from scratch.m3.qa import core_checkpoints, face_depth, gap_sources, scene_bundle, zone_summary
from scratch.m3.refine import geometry, terrain_grid as tg
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

NO_DEPTH, OCCLUDED, FAR, MULTI, THROUGH = 1,2,4,8,16


def flags(obs, far, minimum):
    if (minimum < 1 or far.ndim != 1 or far.dtype != bool or
            any(obs[k].shape != far.shape for k in ('valid','same','occluded','farther_visible'))):
        raise ValueError('mismatched face evidence')
    return ((obs['valid']==0)*NO_DEPTH | (obs['occluded']>=minimum)*OCCLUDED |
            far*FAR | (obs['same']>=minimum)*MULTI |
            (obs['farther_visible']>=minimum)*THROUGH).astype('u1')


def direct(state):
    # Occlusion in other views does not negate matched rays. Keep both flags.
    return (state & (FAR | THROUGH | MULTI)) == MULTI


def sectors(normal, offset):
    # Orient horizontal normals outwards by the body centre (proxy at concavities).
    n = normal[:,:2].copy()
    n[np.sum(n*offset,1)<0] *= -1
    return np.floor(np.arctan2(n[:,1], n[:,0])*2/np.pi + .5).astype(int) % 4


def keys(f, nv):
    a = f.astype('i8')
    b = np.roll(a, 1, axis=1)
    return np.minimum(a,b)*nv+np.maximum(a,b)


def contact(ground, f, nv):
    if not len(ground):
        return np.zeros(len(f),bool)
    key = keys(f,nv)
    pos = np.searchsorted(ground,key).clip(max=len(ground)-1)
    return (ground[pos]==key).any(1)


def clear(ray, a, b, heights):
    length = np.linalg.norm(b-a,axis=1)
    if not len(heights) or not np.isfinite(length).all() or (length<=0).any():
        raise ValueError('invalid clearance probes')
    ok = np.ones(len(a),bool)
    for height in heights:
        for p,q in ((a,b),(b,a)):
            rays = np.column_stack((p+[0,0,height], (q-p)/length[:,None]))
            first = ray.cast_rays(rays.astype('f'),nthreads=2)['t_hit'].numpy()
            ok &= first > length
    return ok


def corridors(ray, grid, ground, cover, mask, cid, lines):
    # Roofed contiguous runs across a footprint in both axes. Probes are
    # potential openings even when there is insufficient evidence to name one.
    row,col = np.where(mask)
    found = tested = skipped = 0
    if not len(row):
        return dict(clear=0, tested=0, missing_terrain=0)
    for axis in (0,1):
        u,v = (col,row) if axis==0 else (row,col)
        ix = np.lexsort((u,v))
        x,y = u[ix],v[ix]
        starts = np.r_[0,np.flatnonzero((np.diff(x)!=1)|(np.diff(y)!=0))+1]
        ends = np.r_[starts[1:],len(x)]-1
        use = (ends-starts+1)>=3
        lo,hi = x[starts[use]]-1, x[ends[use]]+1
        k = y[starts[use]]
        a = np.column_stack((lo,k) if axis==0 else (k,lo))
        b = np.column_stack((hi,k) if axis==0 else (k,hi))
        valid = ((a>=0)&(b<ground.shape[::-1])).all(1)
        skipped += int((~valid).sum())
        a,b = a[valid],b[valid]
        def endpoints(points):
            col,row = points.T
            return np.c_[tg.xy_of(row*grid['nx']+col,grid),ground[row,col]]
        begin,end = endpoints(a), endpoints(b)
        valid = np.isfinite(begin[:,2]) & np.isfinite(end[:,2])
        skipped += int((~valid).sum())
        if not valid.any():
            continue
        tested += int(valid.sum())
        ok = clear(ray,begin[valid],end[valid],[1.5,2.0])
        found += int(ok.sum())
        for first,last,p,q in zip(a[valid][ok],b[valid][ok],begin[valid][ok],end[valid][ok]):
            cover[first[1]:last[1]+1,first[0]:last[0]+1] = True
            lines.append([cid,axis,*p,*q])
    return dict(clear=found, tested=tested, missing_terrain=skipped)


PARTS = ('lower_horizontal','roof','plus_x','plus_y','minus_x','minus_y')


def sections(v,f,ids,body,cut,g,ground,edges,state,ev,directions):
    if len(ids) != body['faces']:
        raise ValueError('candidate changed')
    tri = v[f[ids]].astype(float)
    xyz = tri.mean(1)
    normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area = np.linalg.norm(normal, axis=1)/2
    if not np.all(area>0):
        raise ValueError('bad surface area')
    up = abs(normal[:,2])/(2*area)
    side = sectors(normal,xyz[:,:2]-body['surface_center'][:2])
    low,_,high = body['z_p02_p50_p98_m']
    group = np.where(up>cut,(xyz[:,2]>=(low+high)/2).astype(int),side+2)
    y,x,ok = tg.locations(xyz[:,:2],g)
    level = np.where(ok,ground[y,x],np.nan)
    base = tri[:,:,2].min(1)-level
    foot = np.abs(base)<=g['step']
    near = contact(edges,f[ids],len(v))
    geo,sem = direct(state[ids]),ev[ids]==1
    az = directions[ids].astype('u1')
    diverse = np.unpackbits(az[:,None],axis=1).sum(1)>=2

    def measure(on):
        def total(k):
            return float(area[on & k].sum())
        return dict(faces=int(on.sum()),area_m2=float(area[on].sum()),
                    geometry_m2=total(geo),semantic_m2=total(sem),both_m2=total(sem & geo),
                    multi_direction_m2=total(geo & diverse),
                    through_m2=total((state[ids]&THROUGH)>0),
                    occluded_m2=total((state[ids]&OCCLUDED)>0))
    values = {k:measure(group==i) for i,k in enumerate(PARTS)}
    values.update(foot=measure(foot),all_faces=measure(np.ones(len(ids),bool)),
                  terrain_missing_faces=int(np.isnan(base).sum()),
                  ground_edge_faces=int(near.sum()),near_ground_edge_faces=int((near & foot).sum()),
                  below_estimate_faces=int((base < -g['step']).sum()),
                  min_base_offset_m=float(np.nanmin(base)) if np.isfinite(base).any() else None)
    return values,group


def ground_mask(t, lab, ev, state):
    face = t['face']
    return (t['observed_ground'] & (face>=0) & direct(state)[face] &
            (ev[face]==1) & np.isin(lab[face],[2,4,5]))


def ground_layer(t, seeds, grid, g, opt, area):
    # Replay the original hold-out split on exactly the same cells. Do not
    # train on a held-out cell even if only some subcells were filtered out.
    coarse = tg.medians(t['top'],t['observed_ground'],opt['subcells'])
    z = tg.medians(t['top'],seeds,opt['subcells'])
    j = np.flatnonzero(np.isfinite(coarse))
    rng = np.random.default_rng(opt['seed'])
    hold = j[rng.permutation(len(j))[::opt['holdout_step']]]
    target = tg.xy_of(hold,grid)
    report = {}
    preds = []
    for name,field in [('baseline',coarse),('filtered',z)]:
        avail = np.setdiff1d(np.flatnonzero(np.isfinite(field)),hold)
        pred = tg.interpolate(tg.xy_of(avail,grid),field.ravel()[avail],target,opt)[0]
        err = np.abs(pred-coarse.ravel()[hold])
        preds.append(err)
        report[name] = dict(withheld=len(hold),errors_m=geometry.stats(err[np.isfinite(err)]))
    common = np.isfinite(preds).all(0)
    report['paired_m'] = [geometry.stats(err[common]) for err in preds]
    anchors = np.flatnonzero(np.isfinite(z))
    where = np.flatnonzero(area)
    data = tg.interpolate(tg.xy_of(anchors,grid),z.ravel()[anchors],tg.xy_of(where,g),opt)
    layers = dict(seed=seeds)
    for key,values in zip(('ground','nearest','spread','support'),data):
        field = np.full(area.shape,0 if key=='support' else np.nan,values.dtype)
        field.ravel()[where] = values
        layers[key] = field
    report.update(prior_seed_cells=int(t['observed_ground'].sum()),seed_cells=int(seeds.sum()),
                  estimated_cells=int(np.isfinite(layers['ground']).sum()))
    return layers, report


def run(root,coverage,audit,depth,gaps,out):
    out.mkdir(exist_ok=False)
    info,g,t,reg,_,_ = zone_summary.verify(root,coverage)
    v,f,pack,prod = face_depth.instance_scene.load_product(root)
    lab,ev = pack['label_id'],pack['evidence_type']
    span = load_json(audit/'span_check/report.json')
    dep = load_json(depth/'complete.json')
    gap = load_json(gaps/'complete.json')
    catalog = load_json(root/'bodies2/catalog.json')
    profile = load_json(audit/'body_profiles1/profiles.json')
    survey = load_json(root/'terrain/survey.json')
    tower = load_json(audit/'highsupport1/report.json')
    if (any(x['product']!=prod for x in [span,dep,gap,profile]) or
            tower['original']!=prod or tower['ray_receipt']['receipt']!=dep['receipt'] or
            tower['ray_receipt']['frames']!=dep['views'] or
            catalog['binding']!=info['binding'] or catalog['region']!=info['coverage'] or
            profile['catalog']!=digest(root/'bodies2/catalog.json') or
            span['bindings']['survey']!=digest(root/'terrain/survey.json') or
            dep['code']!=digest(Path(face_depth.__file__)) or gap['grid']!=g or
            dep['faces']!=len(f) or dep['band_m']!=face_depth.BAND or
            gap['code']!=digest(Path(gap_sources.__file__))):
        raise ValueError('foreign surface evidence')
    checked = gap_sources.checked
    with np.load(checked(depth/'observations.npz',dep['sha256'])) as zz:
        obs = dict(zz)
    with np.load(checked(audit/'span_check/subset.npz',span['sha256'])) as zz:
        far = ~zz['keep']
    with np.load(checked(root/'bodies2/cores.npz',catalog['sha256'])) as zz:
        core = zz['candidate']
    core_checkpoints.membership(catalog['candidates'],lab,core,pack['building_instance_id'])
    with np.load(checked(gaps/'cells.npz',gap['outputs']['cells.npz'])) as zz:
        if not np.array_equal(zz['region'],reg):
            raise ValueError('different coverage')
        weak = zz['weak_top']
        missing = zz['missing_reason']>0
    minimum = gap['views']
    state = flags(obs,far,minimum)
    if not len(state)==len(f):
        raise ValueError('wrong face count')
    good = direct(state)
    shape = np.zeros(len(f),'u1')
    seeds = ground_mask(t,lab,ev,state) & ~weak
    grid,_ = geometry.grid_data(coverage)
    domain = (reg&1)>0
    ground,report = ground_layer(t,seeds,grid,g,survey['parameters'], domain | (t['face']>=0))
    if report['baseline']['errors_m']['n']!=survey['validation']['predicted']:
        raise ValueError('different terrain control')
    print('terrain',report,flush=True)
    top = t['face']
    tc = np.where(top>=0,core[top],0)
    with np.load(checked(audit/'highsupport1/rays_private.npz',tower['private'])) as z:
        flat, owner, num = z['flat'],z['owner'],z['measurements'][:,2]
        if (not np.array_equal(np.sort(flat),np.flatnonzero((tc>0)&domain))
                or not np.array_equal(owner,tc.ravel()[flat])):
            raise ValueError('top-grid ownership drift')
    level = ground['ground']
    ground_edges = np.unique(keys(f[np.unique(top[seeds])],len(v)))
    ray = face_depth.ply_scene(v,f)
    protected = np.zeros(top.shape,bool)
    lines,records = [],[]
    by_id = {c['core']:c for c in catalog['candidates']}
    for cid,ids in scene_bundle.groups(core):
        item = by_id[cid]
        stats,part = sections(v,f,ids,item,profile['config']['roof_abs_nz'],g,level,
                              ground_edges,state,ev,obs['directions'])
        shape[ids] = part+1
        cells = owner==cid
        hit = ev[top.ravel()[flat[cells]]]==1
        matched = num[cells]>=minimum
        cross = dict(top=len(hit),sem=int(hit.sum()),same=int(matched.sum()),both=int((hit & matched).sum()))
        mask = (tc==cid)&domain&(shape[top]==2)
        passage = corridors(ray,g,level,protected,mask,cid,lines)
        records.append(dict(core=cid,building=item['building'],top=cross,passage=passage,**stats))
    # No edge/fill authority is granted even where clearance cannot be tested.
    through = (state&THROUGH)!=0
    occ = (state&OCCLUDED)!=0
    ground.update(clearance_guard=protected,segments=np.asarray(lines,float).reshape(-1,8),
                  no_auto_fill=missing|weak|protected|((top>=0)&(through[top]|occ[top])))
    np.savez_compressed(out/'ground.npz',**ground)
    np.savez_compressed(out/'faces.npz',geometry=state,semantic=ev,core=core,part=shape,
                        geometry_anchor=good,occlusion=occ,free_space_conflict=through,
                        source_semantic=lab,official=pack['building_instance_id'],
                        vehicle=pack['vehicle_candidate_id'])
    mix = np.bincount(ev.astype(int)*2+good,minlength=6).reshape(3,2)
    counts = dict(total=len(f),matched=int((obs['same']>=minimum).sum()),
                  tight=int((obs['tight']>=minimum).sum()),anchor=int(good.sum()),
                  occlusion=int(occ.sum()),through=int(through.sum()),far=int(far.sum()),
                  no_valid=int((obs['valid']==0).sum()),no_fov=int((obs['inside']==0).sum()),
                  semantic_cross=mix.tolist(),guard_cells=int(protected.sum()),
                  clearance_probes=sum(x['passage']['tested'] for x in records),
                  clearance_open=len(lines),contact_bodies=sum(x['near_ground_edge_faces']>0 for x in records))
    publish(out/'complete.json',dict(product=prod,code=digest(Path(__file__)),catalog=profile['catalog'],
        inputs=dict(depth=digest(depth/'complete.json'),gaps=digest(gaps/'complete.json'),
                    profiles=digest(audit/'body_profiles1/profiles.json'),span=digest(audit/'span_check/report.json'),
                    survey=digest(root/'terrain/survey.json'),tower=digest(audit/'highsupport1/report.json')),
        outputs={x.name:digest(x) for x in out.glob('*.npz')},faces=counts,grid=g,minimum=minimum,
        ground=report,records=records,parts=['not_body',*PARTS],
        bits=dict(no_depth=NO_DEPTH,obstructed=OCCLUDED,far=FAR,same=MULTI,through=THROUGH),
        note='Surface areas, not footprint. Centroid agreement and top-grid evidence differ. '
             'Contact = shared full source edge with a geometry-supported ground seed, plus '
             'minimum triangle height within one grid step of local terrain. Screen only. '
             'Clear transects at 1.5/2 m over endpoint terrain are protected, not known doors. '
             'Ground estimates are never observations. No permission to fill, move or relabel.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','coverage','audit','depth','gaps','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
