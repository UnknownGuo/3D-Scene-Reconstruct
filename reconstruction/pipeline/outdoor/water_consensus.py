"""Re-observe only supported water groups at their proposed level. No held-out or unregistered photos."""
import hashlib

from observation import Scene, arrays, persist, masks, project
from coreio import *
from scene_pipeline import calibration
from scene_pipeline.water_ledger import check_body_ledger
from scene_pipeline.water_pools import footprint
from scene_pipeline import water_authorization, water_rays, water_survey


def drivers():
    files = ('water_consensus.py', 'scene_pipeline/water_pools.py',
             'scene_pipeline/water_regions.py', 'scene_pipeline/water_ledger.py',
             'scene_pipeline/water_state.py', 'scene_pipeline/water_authorization.py', 'scene_pipeline/water_rays.py',
             'scene_pipeline/water_shores.py', 'scene_pipeline/water_crests.py',
             'scene_pipeline/water_paths.py', 'scene_pipeline/water_channels.py', 'water_guard.py',
             'scene_pipeline/calibration.py', 'scene_pipeline/stereo.py', 'scene_pipeline/water_survey.py',
             'scene_pipeline/receipts.py', 'scene_pipeline/buildings/handoff.py', 'semantic.py',
             'scene_pipeline/buildings/assembly.py', 'scene_pipeline/layers.py',
             'continuity.py', 'builders.py', 'scene_pipeline/lod1/assembly.py', 'scene_pipeline/lod1/v5.py',
             '../src/v5/core.py', '../src/v5/terrain.py', '../src/v5/objects.py', '../src/v5/cars.py',
             'coreio.py', 'observation.py', '../src/rc5/geometry.py', '../src/rc5/vote3d.py')
    return {name: sha(X/name) for name in files}


def _survey_domain(root, source, names):
    """Bind the pixel origin and sampling interval to W1, including equal-size shifts."""
    metric = load(root/'alignment.json')
    extent = load(root/'geometry/extent.json')
    origin = source.get('origin')
    require(source.get('key') == root.parent.name and metric.get('source') == source['digest']
            and origin is not None and metric.get('projection') == origin == extent.get('metric'),
            'water survey extent or reference mismatch')
    files = source['files']
    model = {row['name'] for row in files if row['role'] == 'model'}
    require(len({row['name'] for row in files}) == len(files) and set(names) <= model,
            'ambiguous modelling frames')
    path = root/'map/domain.json'
    require(path.is_file(), 'missing water map domain')
    domain = load(path)
    x0, x1, y0, y1 = extent['bounds']
    size = extent.get('shape')
    require(domain.get('views') == names and domain.get('extent') == extent['bounds']
            and extent.get('spacing') == .5 and size == [2*(y1-y0), 2*(x1-x0)]
            and all(type(n) is int and n > 0 for n in size)
            and domain.get('total') == size[0]*size[1], 'water grid extent or views mismatch')
    return tuple(size), (x0, y0)


def _survey_support(root, size, frames):
    """Reconcile grid occupancy and the semantic pass with the two producers."""
    path = root/'map/evidence.json'
    require(path.is_file(), 'missing water vote evidence')
    votes = load(path)
    require(votes.get('binding') == sha(root/'semantic.json')
            and type(votes.get('frames')) is int and votes['frames'] == frames,
            'water vote source changed')
    extent = load(root/'geometry/extent.json')
    total, crop = extent.get('points'), extent.get('excluded')
    with np.load(root/'map/grid.npz', allow_pickle=False) as archive:
        grid = {k:archive[k] for k in ('num', 'cnt', 'agree') if k in archive.files}
    water_authorization.check_density(size, grid)
    counts = grid['num']
    require(type(total) is int and type(crop) is int and 0 <= crop < total
            and total == load(root/'fusion.json')['points']
            and int(counts.sum(dtype=np.int64)) + crop == total, 'water survey point count changed')


def _replay_frames(root, images, depth):
    """Verify files used in the vote, without decoding the models again."""
    from semantic import signed_frames, sidecar
    batch, masks = signed_frames(root, images)
    depths = frame_index(depth['frames'], images, 'depth.json')
    for name, row in masks.items():
        require(Path(name).name == name, 'invalid water camera name')
        mask = root/'masks'/(Path(name).stem+'.npz')
        surface = root/'mvs/stereo/depth_maps'/(name+'.geometric.bin')
        sidecar(mask, name, batch['source'], images[name], row['sha256'])
        require(mask.is_file() and not mask.is_symlink() and sha(mask) == row['sha256'],
                'water mask changed ' + name)
        require(surface.is_file() and not surface.is_symlink() and sha(surface) == depths[name]['z_sha'],
                'water depth changed ' + name)


def checked_depth(root, *, cameras=None, shape=None, offset=None):
    """A staged depth ledger can be checked before the cameras arrive.

    Projection and replay both require the sparse workspace. In that case
    a hash of today's camera files alone cannot replace the producer's
    record of the calibration used to generate the observations.
    """
    data = calibration.checked_depth(root)
    if not (root/'mvs/sparse').is_dir():
        # A mapped survey cannot become a preflight-only ledger by
        # losing its cameras after the Scene has already been opened.
        if cameras is not None:
            require('calibration' not in load(root/'undistorted.json')
                    and not (root/'geometry/survey.json').exists(),
                    'missing projection calibration')
        return data
    calibration.verify_calibration(root)
    plan = load(root/'dense_plan.json')
    source = load(root/'source.json')
    images = load(root/'undistorted.json')['images']
    require(source['digest'] == fingerprint(source['files']) == plan['source']
            and plan['alignment'] == sha(root/'alignment.json')
            and plan['images'] == sorted(images), 'water survey plan mismatch')
    extent, origin = _survey_domain(root, source, plan['images'])
    require((root/'fusion.json').is_file(), 'missing water fusion record')
    calibration.verify_fusion(root, load(root/'fusion.json'))
    _survey_support(root, extent, len(plan['images']))
    water_survey.verify(root, load(root/'map/domain.json'))
    if cameras is None:
        _replay_frames(root, images, data)
    else:
        rows = frame_index(data['frames'], cameras, 'depth.json')
        for name, frame in cameras.items():
            size = rows[name].get('size')
            require(size == list(frame[-2:]) and all(type(n) is int for n in size),
                    'depth ledger differs from camera')
        require(extent == shape and np.array_equal(offset, origin), 'water grid extent mismatch')
    return data


def classify(m,B,observation,z):
    # Keep the occlusion test shared with the original near-ground pass. A foreground vote
    # does not count as a positive, even when either model also labels the pixel as water.
    usable=(observation<=0)|((z-observation)<=1.15)
    det=(m&32)>0
    seg=B[:,5]>=140
    clash=(B[:,0]>175)|(B[:,6]>170)|(B[:,2]>210)|((m&69)>0)
    positive=(det|seg)&~clash
    dry=(((m&2)>0)|(B[:,1]>140))&~positive
    return usable,np.column_stack([positive,det&~clash,seg&~clash,clash,dry])


def projected(scene, footprint, height):
    h,w=footprint.shape
    ids=np.flatnonzero(footprint)
    y,x=np.divmod(ids,w)

    counters=np.zeros((len(ids),9),'i4')
    pos=np.zeros((len(ids),8),'u2')
    sectors=np.zeros_like(pos)
    logbook=[]
    rays={}
    if len(ids):
        # Use the same two coordinates for validation and projection.
        origin = np.array(scene.o, copy=True)
        depth = checked_depth(scene.root, cameras=scene.fs, shape=footprint.shape, offset=origin)
        points = np.c_[origin+.25+.5*np.column_stack([x,y]), height.flat[ids]]
        require(len(scene.names)<65535 and np.isfinite(points).all(),'unsupported projection dimensions')
        if hasattr(scene, 'view_sources') or (scene.root/'mvs/sparse').is_dir():
            scene.check_views()
        rows = frame_index(depth['frames'], scene.fs, 'depth.json')
        depths = {name: row['z_sha'] for name, row in rows.items()}
        for name,f in scene.fs.items():
            R,t,C,K,W,H=f
            pix,z,ok=project(points,f)
            vec=C-points
            horizontal=vec[:,0]**2+vec[:,1]**2
            ok&=vec[:,2]>.0
            ok&=(vec[:,2]**2>=.43**2*(horizontal+vec[:,2]**2))
            if not ok.any():continue
            ix=np.flatnonzero(ok)
            counters[ix,0]+=1
            packet=scene.mask_dir/(Path(name).stem+'.npz')
            require(name in scene.allowed and sha(packet)==scene.hashes[name],'unknown or unbound image')
            require(sha(scene.depth/(name+'.geometric.bin'))==depths[name],'depth changed')
            det,aux=scene.packet(name)
            x,y=pix[ix].astype('i').T
            sample=masks((H,W),det,False)[y,x]
            B=aux[:,y*aux.shape[1]//H,x*aux.shape[2]//W].T
            image = scene.read_depth(name)
            require(image.shape == (H, W), 'depth map differs from camera')
            observed=image[y,x]
            keep,attributes=classify(sample,B,observed,z[ix])
            valid=ix[keep];attrs=attributes[keep]
            counters[valid,1]+=1
            counters[valid,2:7]+=attrs.astype('i4')
            # Two additional channels retain observed depth near the surface and severe foreground density.
            near=(observed[keep]>0)&(abs(observed[keep]-z[valid])<.55)
            counters[valid,7]+=near
            counters[ix[~keep],8]+=1
            # Avoid counting tiny translations directly overhead as multiple view directions.
            usable=horizontal[valid]>=.08**2*vec[valid,2]**2
            ii=valid[usable]
            q=(np.floor((np.arctan2(vec[ii,1],vec[ii,0])+np.pi)*4/np.pi).astype('i'))%8
            sectors[ii,q]+=1
            k=attrs[usable,0]
            pos[ii[k],q[k]]+=1
            rays[name]=water_rays.encode(ix,keep,attrs,near,usable,q)
            logbook.append([name,len(ix),len(valid),int(attrs[:,0].sum())])
            if len(logbook)%60==0:log('reprojected',len(logbook),'registered views')
    require((counters[:,0]==counters[:,1]+counters[:,8]).all() and (pos<=sectors).all(),'vote accounting')
    return dict(indices=ids,count=counters,azimuth=sectors,yes=pos,**water_rays.pack(rays)),logbook


def pool_observations(groups, refs, raw):
    """Count and bind the votes and directions of each pool, including zero-ray pools."""
    ids = raw['indices']
    require(np.array_equal(ids, np.flatnonzero(groups)), 'observation support changed')
    owner = groups.ravel()[ids]
    records = []
    for ref in refs:
        selected = owner == ref['id']
        counts = raw['count'][selected]
        digest = hashlib.sha256()
        for col in ('indices', 'count', 'azimuth', 'yes'):
            values = raw[col][selected]
            digest.update(str((col, values.dtype.str, values.shape)).encode())
            digest.update(values.tobytes())
        records.append(dict(body=ref['initial'][0], projected=int(selected.sum()),
                            observed=int((counts[:,1] > 0).sum()),
                            totals=counts.sum(axis=0,dtype=np.int64).tolist(),
                            digest=digest.hexdigest()))
    return records


def vote_identity(binding, frames, pools, *, rays=None):
    """A camera group casts classification votes at one parent's proposed heights.

    Acquisition epoch is not present in these counters. The collection time
    is deliberately excluded so repeating a projection does not add evidence.
    """
    source = dict(inputs=binding, frames=sorted(frames), pools=sorted(pools, key=lambda p:p['body']), rays=rays)
    return dict(version=1, rays=rays, kind='classification', scope='screened parent footprint',
                frame_count=len(frames), digest=fingerprint(source))


def bind(root):
    checked_depth(root)
    names=['source.json','semantic.json','depth.json','undistorted.json','dense_plan.json','geometry/extent.json',
           'map/plane.npz','map/water.npz','map/water.json']
    for record in ('map/domain.json', 'fusion.json', 'map/evidence.json', 'map/semantic_votes.npz'):
        if (root/record).is_file():
            names.append(record)
    return {n:sha(root/n)for n in names}


def projection_binding(root):
    water_survey.check_evidence(root)
    # bind() also serves depth-only preflight, before the grid and camera
    # bundle are staged. A collected observation always needs the full set.
    names = ['alignment.json','map/grid.npz']
    sparse = root/'mvs/sparse'
    cameras = sorted(f for f in sparse.glob('*') if f.is_file())
    require(cameras and all((root/n).is_file() for n in names),'missing projection inputs')
    manifest = bind(root).copy()
    names.extend('mvs/sparse/'+f.name for f in cameras)
    manifest.update({n:sha(root/n) for n in names})
    return manifest


def collect(site,batch,tag):
    path_for(site,tag)
    root=path_for(site,batch)
    dest=X/'checks'/site/tag
    require(not dest.exists() and dest.resolve()==dest,'new check path required')
    with exclusive(dest,'observe-water'):
        manifest=projection_binding(root)
        water=arrays(root/'map/water.npz')
        ledger=load(root/'map/water.json')
        check_body_ledger(water,ledger['bodies'],ledger['cells'],'projection')
        audit={}
        groups,z,refs=footprint(arrays(root/'map/plane.npz'),water,audit=audit)
        log('groups',refs)
        reads,frames=projected(Scene(root,check=False),groups,z)
        require(projection_binding(root)==manifest,'changed inputs')
        proof=water_rays.verify(reads,frames)
        output=dest/'observation.npz'
        persist(output,**reads,groups=groups,level=z)
        pools = pool_observations(groups, refs, reads)
        save(dest/'record.json',dict(time=stamp(),site=site,run=batch,binding=manifest,groups=refs,views=frames,
             accounting=audit,drivers=drivers(),pools=pools,
             identity=vote_identity(manifest, frames, pools, rays=proof),
             data=sha(output),driver=sha(__file__),contract=sha(X/'SURFACE_REVIEW.md')))
        log('groups',len(refs),'view count',len(frames),'projected cells',len(reads['indices']))


if __name__=='__main__':
    collect(*sys.argv[1:])
