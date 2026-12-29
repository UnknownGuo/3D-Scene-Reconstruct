"""Guarded, late water correction for a coarse model. No editing of upstream observations or object solids."""
from coreio import *
from scene_pipeline.water_ledger import check_body_ledger
from observation import arrays,persist,extend
from builders import floor_test
from structure_pass import input_links
from lock_scene import mutable
import water_consensus
from scipy import ndimage as nd
from scene_pipeline.water_pools import footprint, veto, incompatible
from scene_pipeline import water_state, water_survey
from scene_pipeline.water_regions import CROSS
from scene_pipeline import water_authorization as auth
from scene_pipeline.water_authorization import characterize, grow, solid_bed
from scene_pipeline.lod1.ground import lower_under_roofs
import math
import shutil

def check_vote_packet(shape, mask):
    """Validate count and index contracts of water_consensus.projected before casting."""
    ids, counts = mask['indices'], mask['count']
    az, pos = mask['azimuth'], mask['yes']
    require(ids.ndim == 1 and ids.dtype.kind in 'iu', 'invalid water indices')
    require(np.all(ids >= 0) and np.all(ids < math.prod(shape)), 'water index out of range')
    # The projector uses flatnonzero. Avoid sorting again for its normal ordered output.
    require(np.all(ids[1:] > ids[:-1]) or np.unique(ids).size == ids.size,
            'duplicate water index')
    require(counts.shape == (ids.size, 9) and az.ndim == 2 and az.shape == pos.shape
            and az.shape[0] == ids.size and az.shape[1] > 0, 'water vote dimensions')
    for field in (counts, az, pos):
        # One observation per camera. The producer limits the camera count to fit uint16.
        require(field.dtype.kind in 'iu' and np.all(field >= 0)
                and np.all(field <= np.iinfo(np.uint16).max), 'invalid water vote count')
    _, n, wet, detector, segmenter, conflict, dry, near, _ = counts.astype('i').T
    require(np.all((detector <= wet) & (segmenter <= wet) & (wet <= detector + segmenter)),
            'inconsistent water vote union')
    require(np.all((wet + conflict <= n) & (wet + dry <= n) & (near <= n)),
            'inconsistent water evidence')
    # Overhead views may have no azimuth bin.
    require(np.all(pos <= az) and np.all(pos.sum(axis=1) <= wet)
            and np.all(az.sum(axis=1) <= n), 'inconsistent directional votes')


def link_gate(s,mask,level):
    check_vote_packet(s, mask)
    # Columns in the source index are total rays, usable, positive, SAM, ADE,
    # conflict, dry support, level support and occluded.
    v,n,yes,det,seg,bad,dry,close,occ=mask['count'].astype('i').T
    pos=mask['yes'].astype('i')
    directions=np.count_nonzero((pos>=2)&(2*pos>=mask['azimuth']),axis=1)
    ok=(n>=8)&(yes*5>=n*3)&(det>=3)&(seg>=3)&(bad*6<=n)&(occ<=n)&(directions>=3)
    require((v==n+occ).all() and (yes<=n).all() and (det<=n).all() and (seg<=n).all(),'impossible vote counts')
    def full(a):
        out=np.zeros(s,dtype=a.dtype);out.flat[mask['indices']]=a;return out
    # Mirror the existing 8-view, 60% and conflict bounds for dry evidence.
    dry_bed = (n >= 8) & (dry*5 >= n*3) & (bad*6 <= n) & (occ <= n)
    return dict(clear=full(ok),dry_bed=full(dry_bed),observations=full(n),wet=full(yes),detector=full(det),auxiliary=full(seg),
                conflict=full(bad),directions=full(directions),plane=level)


def active_solid(out):
    blocked=np.load(out/'built.npy', allow_pickle=False)
    # Buffer actual vehicle geometry and wheel coordinates. A constant radius is unreliable
    # for mixed sizes and poses. Include candidate vehicles and all tree stem locations.
    assets={}
    for t in water_state.buildings(out, blocked):
        if t['cls']=='building':continue
        x,y=np.array(t['center'][:2])*2
        radius=1.0
        if t['cls']=='vehicle':
            key=t['template']
            if key not in assets:
                path=P/'assets/vehicles'/(key+'.npz')
                require(path.resolve()==path and path.parent==P/'assets/vehicles','bad template')
                with np.load(path) as f:assets[key]=(np.vstack([f['v'],f['contacts']]),sha(path))
            local,digest=assets[key]
            require(digest==t['asset'],'wrong vehicle')
            scale=np.asarray(t.get('template_scale',[1.,1.,1.]))
            R=np.array(t['R'])
            require(np.allclose(R@R.T,np.eye(3),atol=1.e-4),'vehicle pose')
            xy=((local*scale)@R.T)[:,:2]
            radius=np.linalg.norm(xy,axis=1).max()+1.
        # Include whole cell whenever its centre is within a half-diagonal of the buffer.
        r=radius*2+np.sqrt(.5)
        i,j=int(x),int(y)
        u,v=int(np.ceil(r)),int(np.ceil(r))
        yy,xx=np.ogrid[max(0,j-v):min(blocked.shape[0],j+v+1),max(0,i-u):min(blocked.shape[1],i+u+1)]
        if yy.size and xx.size:
            blocked[yy,xx]|=(xx+.5-x)**2+(yy+.5-y)**2<=r*r
    return blocked


def _check_groups(a,w,raw,refs):
    groups, level = raw['groups'], raw['level']
    require(groups.shape == level.shape == a['w'].shape and groups.dtype.kind in 'iu'
            and (groups >= 0).all() and level.dtype.kind == 'f'
            and np.isfinite(level[groups > 0]).all() and np.isnan(level[groups == 0]).all()
            and raw['azimuth'].shape[1] == 8
            and np.array_equal(raw['indices'], np.flatnonzero(groups)),
            'water projection footprint mismatch')
    require(all(type(ref['id']) is int for ref in refs)
            and sorted(ref['id'] for ref in refs) == np.unique(groups[groups > 0]).tolist(),
            'unaccounted water group')
    require(np.array_equal(a['w'],w['w']) and np.array_equal(a['level'],w['level'],equal_nan=True),
            'different geometry and water records')
    if 'un' in w:
        require(np.array_equal(a['ambig'], w['un']), 'different ambiguous water records')
    usable, positive = raw['count'][:, 1:3].astype(np.int64).T
    overhead = usable - raw['azimuth'].sum(axis=1, dtype=np.int64)
    unbinned_wet = positive - raw['yes'].sum(axis=1, dtype=np.int64)
    require(np.all(unbinned_wet <= overhead), 'missing directional water votes')


def _owner(seed, part, w, ref, level):
    require(seed.any() and nd.label(seed, CROSS)[1] == 1, 'missing or disconnected water seed')
    if 'body' in w:
        ids = np.unique(w['body'][seed]).tolist()
        require(len(ids) == 1 and ids[0] > 0 and ids == ref['initial']
                and np.array_equal(w['body'] == ids[0], seed), 'incomplete or mixed water owner')
    else:
        # The array-only interface accepts one connected seed. On disk a
        # complete body ledger is mandatory before this function is called.
        ids = [ref['id']]
    require(int(seed.sum()) == ref['seed'] and int((w['w'][seed] == 2).sum()) == ref['stable']
            and int(part.sum()) == ref.get('support', int(part.sum())), 'water seed changed')
    h = ref['level']
    require(np.isfinite(h) and np.all(level[part] == h) and np.all(w['level'][seed] == h),
            'projection changed pool level')
    return int(ids[0])


def classify(a,w,p,g,direct,blocked,raw,report, *, from_disk=False):
    old=a['w']>0
    auth.check_measurements(p, g, from_disk=from_disk)
    groups, plane = raw['groups'], raw['level']
    ev=link_gate(old.shape,raw,plane)
    _check_groups(a,w,raw,report['groups'])
    for field in (direct, blocked, p['e'], p['good']):
        require(field.shape == old.shape and field.dtype == bool, 'invalid water protection grid')
    excluded = direct | blocked | veto(p,w)
    authorized = groups
    if 'body' in w and 'v' in p:
        authorized, _, _ = footprint(p, w, protected=direct | blocked)
    add=np.zeros_like(old)
    bed=np.zeros_like(old)
    observations=np.isin(a['src'],[1,3])
    results=[]
    trace = dict(origin=np.zeros(old.shape, 'i'), height_support=np.zeros_like(old),
                 decision=np.zeros(old.shape, 'u1'), direct=direct, solid=blocked,
                 excluded=excluded, authorized=authorized)
    decision = trace['decision']
    observed = {r['body']:r['digest'] for r in report.get('pools', ())}
    for ref in sorted(report['groups'], key=lambda r:r['id']):
        part=groups==ref['id']
        seed=part&old
        owner=_owner(seed,part,w,ref,plane)
        h=ref['level']
        high=incompatible(p,h)
        dry=excluded|high|(authorized!=ref['id'])
        supported=ev['observations']>0
        item=dict(group=ref['id'],body=owner,level=h,before=int(seed.sum()),add=0,withdraw=0,shift=0,
                  unresolved=int((part&~old&(authorized!=ref['id'])).sum()),
                  projected=int(part.sum()), observed=int((supported&part).sum()),
                  observed_seed=int((supported&seed).sum()), clear=int((ev['clear']&part).sum()),
                  eligible_seed=int((seed&~dry).sum()), rays=int(ev['observations'][part].sum()),
                  retained_direct=int((direct&part).sum()),protected=int((blocked&part).sum()),
                  high_object=int((high&part&~old).sum()))
        results.append(item)
        # Removal requires evidence about the original *whole* temporary
        # surface. This profile is never used to allow or deny growth.
        if owner in observed:
            item['observation'] = observed[owner]
            item['vote_set'] = report['identity']['digest']
        profile = characterize(seed, p, g, ev)
        item['withdrawal_profile'] = profile
        withdraw = (solid_bed(profile, ref['stable']) and not excluded[seed].any()
                    and p['good'][seed].all() and np.isfinite(p['z'][seed]).all()
                    and ev['dry_bed'][seed].all())
        eligible = seed & ~dry
        free = part & ~old & ~dry
        origin, measured, growth, components = auth.local_support(eligible, free, p, g, ev, h)
        trace['origin'][part] = origin[part]
        trace['height_support'] |= measured
        item.update(measured_seed=int(measured.sum()), components=components)
        decision[part] = auth.DECISIONS.index('unassigned claim')
        decision[part & high] = auth.DECISIONS.index('incompatible height')
        decision[part & excluded] = auth.DECISIONS.index('protected')
        decision[seed] = auth.DECISIONS.index('excluded seed')
        decision[eligible] = auth.DECISIONS.index('original seed')
        decision[free] = auth.DECISIONS.index('insufficient votes')
        decision[free & ev['clear']] = auth.DECISIONS.index('no supported frontier')
        if withdraw:
            require(not growth.any(), 'conflicting withdrawal and extension')
            bed |= seed
            decision[seed] = auth.DECISIONS.index('returned bed')
            item.update(action='withdraw sloping temporary surface', withdraw=int(seed.sum()))
            continue
        if not growth.any():
            item['action'] = ('no corroborated extension' if any(
                c['reason'] == 'supported' for c in components) else 'insufficient near-level evidence')
            continue
        add |= growth
        decision[growth] = auth.DECISIONS.index('provisional addition')
        item.update(action='join repeated water observations',add=int(growth.sum()),
                    previous_anchor=int((growth&observations).sum()),previous_gap=int((growth&a['ambig']).sum()),
                    minimum_directions=int(ev['directions'][growth].min()),
                    weakest_fraction=float(np.min(ev['wet'][growth]/ev['observations'][growth])))
    require(not (add&(old|excluded|~ev['clear'])).any(),'unapproved addition')
    require(not (bed&((a['w']!=4)|excluded)).any(),'changed stable water')
    # Reprojection at a W1 level supplies no independent estimate of a
    # different height. Preserve the adjust channel for readback validation.
    return dict(add=add,retire=bed,adjust=np.zeros_like(old),prior_anchor=observations&add,
                groups=groups,**ev,**trace),results


def update(a,water,materials,p,g,semantics,delta):
    mask=delta['add'];retire=delta['retire'];shift=delta['adjust']
    require(all(b.dtype==bool and b.shape==a['w'].shape for b in (mask,retire,shift,delta['prior_anchor'])),
            'invalid water change mask')
    require(not shift.any() and not (mask & (a['w']>0)).any()
            and not (retire & (a['w']!=4)).any() and np.isfinite(delta['plane'][mask]).all(),
            'unauthorized level or membership change')
    before=a
    a={k:v.copy()for k,v in a.items()}
    w={k:v.copy()for k,v in water.items()}
    m={k:v.copy()for k,v in materials.items()}
    a['h'][mask]=np.nan;a['a'][mask]=np.nan;a['src'][mask]=0
    a['w'][mask]=4;a['level'][mask|shift]=delta['plane'][mask|shift]
    a['ambig'][mask]=False;a['cls'][mask]=6
    m['reason'][mask]=5
    # Recovered sloped beds stay display-only even when densely measured.
    a['w'][retire]=0;a['level'][retire]=np.nan;a['ambig'][retire]=False
    a['h'][retire]=p['z'][retire];a['src'][retire]=4;a['a'][retire]=np.nan
    hard=retire&(semantics['scores'][:,:,1]>=5)&(g['vote'][:,:,1]>=.30)
    a['cls'][retire]=0;a['cls'][hard]=2;m['reason'][retire]=0;m['reason'][hard]=4
    # No road evidence is added from the display class.
    require(not m['direct'][mask|retire].any(),'dry anchor overlapped')
    obs=np.isin(a['src'],[1,3]);was=np.isin(before['src'],[1,3])
    require(np.array_equal(obs,was&~delta['prior_anchor']),'changed ground membership')
    require(np.array_equal(before['h'][obs],a['h'][obs]) and np.array_equal(before['src'][obs],a['src'][obs]),'ground perturbation')
    stable=before['w']==2
    require(np.array_equal(a['w']==2,stable) and np.array_equal(before['level'][stable],a['level'][stable]),'stable level changed')
    require(np.all(np.isfinite(a['level'])==(a['w']>0)) and not ((a['src']>0)&(a['w']>0)).any(),'water overlap')
    require(np.array_equal(before['h'][~(mask|retire)],a['h'][~(mask|retire)],equal_nan=True),'external surface drift')
    a['dist']=nd.distance_transform_edt(~obs)*.5
    a['dtm']=extend(a['h'],a['src']>0)
    a['r']=np.where(p['good'],p['z']-a['dtm'],0)
    w.update(w=a['w'],level=a['level'],un=a['ambig'])
    w['body'][retire]=0
    return a,w,m


def same_record(left, right):
    """JSON booleans must not replace numeric IDs, counts or version numbers."""
    def encode(value):
        return json.dumps(value, sort_keys=True, default=conv, allow_nan=False)
    return encode(left) == encode(right)


def authorization(parent):
    return dict(version=1, partition=parent.get('partition'), decisions=list(auth.DECISIONS),
                observations='classification at parent level', height='eligible measured parent cells',
                frames='record.views', origins='local to projection group')


def counts(land, water):
    return dict(water=int((land['w'] > 0).sum()), ambiguous=int(land['ambig'].sum()),
                disputed=int(np.count_nonzero(water.get('disputed', False))))


# Terrain and occupants can legitimately change after a projection.
# Lock the state used by this write, not the earlier schedule.
SHARED_LAYERS = ('built.npy', 'inventory.json', 'solids.npz', 'plane.npz',
                 'grid.npz', 'domain.json', 'semantic_votes.npz', 'evidence.json')


def _observation_dir(root, tag):
    path_for(root.parent.name, tag)
    where = X/'checks'/root.parent.name/tag
    require(where.resolve() == where, 'invalid evidence path')
    return where


def _map_history(root, trail):
    """Structure links were checked by terrain_source. Continue at the map producer."""
    from water_guard import _screened_map
    for name in trail:
        link = root/'map'
        require(root.name == name and link.is_symlink(), 'water map chain changed')
        root = (root/link.readlink()).parent
    owners = {}
    screened = _screened_map(root/'map', owners=owners)
    require(screened or not owners, 'review requires a screened water map')
    return owners


def parent_inputs(root, tag):
    water_survey.check_evidence(root)
    where = _observation_dir(root, tag)
    layers = (*SHARED_LAYERS, 'land.npz', 'materials.npz', 'water.npz', 'water.json', 'Scene.blend')
    if (root/'assembly/coarse.json').is_file():
        layers += ('coarse.json',)
    inputs = dict(version=2 if 'coarse.json' in layers else 1,
                  parent={k:sha(root/'assembly'/k) for k in layers},
                  record=sha(where/'record.json'), rays=sha(where/'observation.npz'))
    trail = {}
    if (root/'structure.json').is_file():
        original, trail = water_state.terrain_source(root, inputs['parent']['land.npz'])
        inputs['terrain'] = dict(origin=original, revisions=trail)
    owners = _map_history(root, trail)
    if owners:
        inputs['water_map'] = dict(version=1, owners=owners)
    if (root/'diagnostics/health.json').is_file() or (root/'assembly/pre_mesh.json').is_file():
        inputs['quality'] = {key:sha(root/key) for key in water_state.REPORTS}
    return inputs


def _verify_inputs(parent, out, proof):
    require(type(proof.get('tag')) is str and type(proof.get('record')) is str,
            'missing water evidence identity')
    current = parent_inputs(parent, proof['tag'])
    require(current['record'] == proof['record'] and same_record(current, proof.get('inputs')),
            'water evidence or parent assembly changed')
    for name in SHARED_LAYERS:
        require(sha(out/name) == current['parent'][name], 'changed water input ' + name)


def _verify_links(parent, child):
    """All shared inputs come directly from the named parent, including the map."""
    from scene_pipeline.buildings.handoff import SHARED_INPUTS
    require(child != parent and child.parent == parent.parent
            and parent.resolve() == parent and child.resolve() == child, 'invalid water handoff')
    for name in SHARED_INPUTS:
        link = child/name
        require(link.is_symlink() and link.parent/link.readlink() == parent/name
                and (parent/name).exists(), 'broken water handoff ' + name)


def _shared_survey(parent, child):
    _verify_links(parent, child)
    binding = water_consensus.projection_binding(child)
    for name in ('masks/binding.json', 'models.json', 'matches.json', 'features.json'):
        binding[name] = sha(child/name)
    return binding


def artifacts(out):
    water_survey.check_evidence(out.parent)
    bound = {key:sha(out/key) for key in ('water.npz','water.json','land.npz','materials.npz',
                                          'water_evidence.npz','plane.npz','grid.npz')}
    for name in ('assembly/coarse.json', 'assembly/Scene.blend', 'assembly/qa.json',
                 'diagnostics/health.json', 'assembly/domain.json', 'geometry/extent.json', 'map/domain.json', 'fusion.json',
                 'assembly/evidence.json', 'assembly/semantic_votes.npz', 'map/evidence.json',
                 'map/semantic_votes.npz'):
        if (out.parent/name).is_file():
            bound[name] = sha(out.parent/name)
    root = out.parent
    if (root/'surface.json').is_file():
        proof = load(root/'surface.json')
        if 'parent' in proof:
            name = proof['parent']
            require(type(name) is str and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}', name),
                    'invalid water parent name')
            parent = root.parent/name
            # A native W2 plan requires a mapped survey. A detached
            # ledger can be inspected but cannot acquire this binding.
            if (parent/'map/domain.json').is_file():
                bound['survey'] = _shared_survey(parent, root)
                _verify_inputs(parent, out, proof)
    bound['drivers'] = water_consensus.drivers()
    bound['contract'] = sha(X/'SURFACE_REVIEW.md')
    return bound


def require_same(expected, actual, label):
    require(set(expected) == set(actual), label + ' fields')
    for key, value in expected.items():
        require(value.dtype == actual[key].dtype
                and np.array_equal(value, actual[key], equal_nan=True), label + ' ' + key)


def check_assembly(root, *, for_write=False):
    """Accept an identical map or the documented, reproducible grade derivation."""
    base, source = root/'assembly', root/'map'
    for name in ('grid.npz', 'water.npz', 'water.json'):
        require(sha(source/name) == sha(base/name), 'assembly changed ' + name)
    if (source/'domain.json').is_file():
        require((base/'domain.json').is_file(), 'missing assembly domain')
        for name in ('evidence.json', 'semantic_votes.npz'):
            require((source/name).is_file() and (base/name).is_file()
                    and sha(source/name) == sha(base/name), 'assembly changed ' + name)
        mapped, assembled = load(source/'domain.json'), load(base/'domain.json')
        # The roof correction changes only the stored plane and its provenance.
        require(not {'terrain_votes', 'terrain_land'} & mapped.keys(), 'map cannot declare assembly votes')
        expected = dict(mapped, plane=sha(base/'plane.npz'))
        if for_write or 'terrain_votes' in assembled:
            expected['terrain_votes'] = water_survey.GRID_VOTES
        trail = {}
        if for_write or 'terrain_land' in assembled:
            original, trail = water_state.terrain_source(root, sha(base/'land.npz'))
            expected['terrain_land'] = original
        require(same_record({k:v for k, v in assembled.items() if k != 'roof_guard'}, expected),
                'assembly domain changed')
        if for_write:
            _map_history(root, trail)
    if sha(source/'plane.npz') == sha(base/'plane.npz'):
        return
    domain = load(base/'domain.json')
    require(domain['plane'] == sha(base/'plane.npz'), 'unbound assembly plane')
    corrected, changes = lower_under_roofs(arrays(source/'grid.npz'), arrays(source/'plane.npz'))
    # The assembly writer serializes each fitted slope vector as a JSON array.
    stored = [dict(row, slope=conv(row['slope'])) for row in changes]
    require(stored == domain.get('roof_guard'), 'assembly grade provenance')
    require_same(corrected, arrays(base/'plane.npz'), 'assembly derivation')


def check_screen(water, ledger, plane, *, preview=False):
    """Require a reproducible current partition for every production write."""
    from water_guard import screen
    from scene_pipeline.water_regions import ABOVE_M, voted_water
    require('disputed' in water and 'disputed_cells' in ledger and 'before' in ledger,
            'water review requires a screened parent')
    wet = water['w'] > 0
    require(not (wet & ~voted_water(plane['v'])).any(), 'stale parent water observations')
    if 'partition' not in ledger:
        # Only the observation planner can display historical proposals.
        # A partial native record cannot fall back to this read-only route.
        native = {'inside_support', 'edge_support', 'positive_views', 'sam2', 'ade2', 'height_fit'}
        require(preview and not ({'candidates', 'blocked'} & ledger.keys())
                and not ({'initial_body', 'rejection'} & water.keys())
                and not ledger['disputed_cells'] and not ledger['rejected']
                and not any(native.intersection(r) for r in ledger['bodies'])
                and np.all(water['w'][wet] == 4) and plane['good'][wet].all()
                and np.all(np.abs(plane['z'][wet]-water['level'][wet]) <= ABOVE_M),
                'missing W1 partition, read-only observations')
    approved, evidence = screen(water, ledger, plane)
    require_same(approved, water, 'parent failed repeated screen')
    require(evidence['cells'] == ledger['cells'], 'screened water changed')


def check_projection(root, raw, index, *, preview=False):
    """Rebuild the exact per-body domains before trusting projected votes."""
    source = root/'map'
    water = arrays(source/'water.npz')
    counts = {}
    plane = arrays(source/'plane.npz')
    check_screen(water, load(source/'water.json'), plane, preview=preview)
    groups, z, refs = water_consensus.footprint(plane, water, audit=counts)
    require(same_record(index['groups'], refs) and same_record(index.get('accounting'), counts)
            and np.array_equal(raw['groups'], groups) and np.array_equal(raw['level'], z, equal_nan=True),
            'stale water footprint')
    check_vote_packet(groups.shape, raw)
    require(same_record(index.get('pools'), water_consensus.pool_observations(groups,refs,raw)),
            'observation assignment changed')
    views = index['views']
    names = [row[0] for row in views]
    model = {row['name'] for row in load(root/'source.json')['files'] if row['role']=='model'}
    registered = set(load(root/'undistorted.json')['images'])
    require(len(names) < 65535 and all(type(n) is str for n in names)
            and len(names) == len(set(names)) and set(names) <= (model & registered),
            'invalid observation views')
    if not preview:
        require(registered <= model, 'registered camera outside model set')
        with np.load(source/'grid.npz', allow_pickle=False) as grid:
            counts = {key:grid[key] for key in ('num', 'agree', 'cnt') if key in grid.files}
            auth.check_camera_counts(plane, counts, len(registered))
    require(all(len(row) == 4 and all(type(n) is int for n in row[1:])
                and 0 <= row[3] <= row[2] <= row[1] <= len(raw['indices']) for row in views),
            'invalid observation totals')
    rays = water_consensus.water_rays.verify(raw, views)
    identity = water_consensus.vote_identity(index['binding'], views, index['pools'], rays=rays)
    require(same_record(index.get('identity'), identity),
            'water vote identity changed')
    require([sum(row[k] for row in views) for k in (1,2,3)] == raw['count'][:,:3].sum(axis=0).tolist()
            and np.all(raw['count'][:,0] <= len(names)), 'observation counts not bound to cameras')


def provenance(root,tag,for_write=True):
    where = _observation_dir(root, tag)
    index=load(where/'record.json')
    origin=path_for(root.parent.name,index['run'])
    require(index['site']==root.parent.name and water_consensus.projection_binding(origin)==index['binding']
            and (origin==root or water_consensus.projection_binding(root)==index['binding']),'sources changed')
    require(sha(where/'observation.npz')==index['data'] and sha(water_consensus.__file__)==index['driver']
            and index.get('drivers')==water_consensus.drivers(),'projection changed')
    require(index['contract']==sha(X/'SURFACE_REVIEW.md'),'protocol drift')
    check_assembly(root, for_write=for_write)
    raw=arrays(where/'observation.npz')
    check_projection(root,raw,index,preview=not for_write)
    return raw,index,sha(where/'record.json')


def body_records(w, old, water, changes, items, groups):
    """Keep temporary IDs. Stable bodies can only acquire separate provisional children."""
    body = water['body']
    retired = changes['retire']
    records = {}
    for row in old['bodies']:
        cells = w['body'] == row['id']
        if retired[cells].any():
            require(retired[cells].all() and (w['w'][cells] == 4).all(), 'partial pool removal')
        else:
            records[row['id']] = row.copy()
    seq = max((row['id'] for row in old['bodies']), default=0)
    if 'initial_body' in w:
        seq = max(seq, int(w['initial_body'].max(initial=0)))
    for item in sorted(items, key=lambda r:r['group']):
        mask = changes['add'] & (groups == item['group'])
        count = int(mask.sum())
        require(count == item['add'], 'unaccounted pool extension')
        if not count:
            continue
        # Recover the parent from the shared edge even for an array-only proposal.
        edges = nd.binary_dilation(mask, CROSS) & (w['w'] > 0)
        parents = np.unique(w['body'][edges]).tolist()
        require(len(parents) == 1 and parents[0] == item.get('body', parents[0])
                and parents[0] in records, 'ambiguous extension parent')
        key = parents[0]
        parent = records[key]
        require(np.all(w['level'][edges] == item['level']), 'extension level differs from parent')
        if (w['w'][edges] == 4).all():
            body[mask] = key
            # The W1 evidence describes the original cells only.
            records[key] = dict(id=key, source='temporary', level=parent['level'],
                                cells=parent['cells']+count, prior=parent,
                                added=count, witness_group=item['group'])
        else:
            labels, size = nd.label(mask, CROSS)
            for j in range(1, size+1):
                seq += 1
                require(seq <= np.iinfo(body.dtype).max, 'water body ID overflow')
                piece = labels == j
                require((nd.binary_dilation(piece, CROSS) & edges).any(), 'unattached extension')
                body[piece] = seq
                n = int(piece.sum())
                records[seq] = dict(id=seq, source='temporary', level=item['level'], cells=n,
                                    parent_body=key, added=n, witness_group=item['group'])
    for key in records:
        require(nd.label(body == key, CROSS)[1] == 1, 'disconnected child pool')
    rows = [records[k] for k in sorted(records)]
    check_body_ledger(water,rows,int((water['w']>0).sum()),'child')
    return rows


def plan(root,tag,for_write=False):
    """Preview legacy plans without granting publication rights."""
    r=root/'assembly'
    raw,proof,ref=provenance(root,tag,for_write)
    a, height = water_state.read_layer(r/'land.npz')
    w,p,g,mat=[arrays(r/(n+'.npz')) for n in ['water','plane','grid','materials']]
    observed = water_state.check_parent(r, a, height, mat)
    logbook=load(r/'water.json')
    check_body_ledger(w,logbook['bodies'],logbook['cells'],'plan')
    protected = water_state.road_limits(root, height, mat['direct'])
    delta,items=classify(a,w,p,g,protected,active_solid(r),raw,proof,from_disk=True)
    # A late keep-out constrains reachability and writing, but cannot
    # relabel bare ground as an observed road in the exported materials.
    extra = protected & ~observed
    if extra.any():
        mat = dict(mat, direct=observed)
        delta.update(direct=observed, late_protection=extra)
        for item in items:
            part = raw['groups'] == item['group']
            item.update(retained_direct=int((observed & part).sum()),
                        late_protection=int((extra & part).sum()))
    log(root.parent.name,[(v['group'],v['action'],v['before'],v['add'],v['withdraw'],v['shift']) for v in items])
    return delta,items,ref,(a,w,p,g,mat),raw


def run(root,dest,tag):
    require(not dest.exists(),'new output directory required')
    mutable(dest)
    mapped = (root/'map/domain.json').is_file()
    inputs = parent_inputs(root, tag) if mapped else None
    changes,items,ref,parts,raw=plan(root,tag,for_write=True)
    base=root/'assembly'
    a,w,p,g,mat=parts
    if inputs is not None and 'quality' in inputs:
        _, _, reports = water_state.quality(root, inputs['parent']['Scene.blend'], a)
        require(reports == inputs['quality'], 'quality changed before water write')
    old=load(base/'water.json')
    check_body_ledger(w,old['bodies'],old['cells'],'parent')
    primary=changes['add'];bed=changes['retire']
    if not (primary|bed|changes['adjust']).any():
        log('no eligible changes, retained',root.name);return
    with exclusive(dest,'water'):
        input_links(root,dest)
        out=dest/'assembly';out.mkdir()
        for n in ['grid.npz','plane.npz','domain.json','semantic_votes.npz','evidence.json','vehicle_audit.json',
                  'inventory.json','solids.npz','buildings.json','trees.json','vehicles.json','facades.json','built.npy','section_evidence.npz']:
            src=base/n
            if src.is_file():
                shutil.copyfile(src,out/n)
                require(sha(out/n)==sha(src),'failed to copy '+n)
        aft,water,covered=update(a,w,mat,p,g,arrays(out/'semantic_votes.npz'),changes)
        records=body_records(w,old,water,changes,items,raw['groups'])
        persist(out/'land.npz',**aft);persist(out/'materials.npz',**covered);persist(out/'water.npz',**water)
        persist(out/'water_evidence.npz',**changes)
        stats0=dict(parent=root.name,tag=tag,parent_sha=sha(base/'Scene.blend'),record=ref,
                    code=sha(__file__),ledger=sha(X/'scene_pipeline/water_ledger.py'),
                    detail=items, authorization=authorization(old),
                    **{'old_'+k:v for k, v in counts(a, w).items()},
                    **{'new_'+k:v for k, v in counts(aft, water).items()},
                    added=int(primary.sum()),returned_bed=int(bed.sum()),shifted=int(changes['adjust'].sum()),
                    former_ground=int(changes['prior_anchor'].sum()),retained_ground=int(np.isin(aft['src'],[1,3]).sum()),
                    direct_preserved=int(covered['direct'].sum()),evidence=sha(out/'water_evidence.npz'))
        if mapped:
            stats0['inputs'] = inputs
        require(stats0['new_water'] == stats0['old_water']+stats0['added']-stats0['returned_bed']
                and stats0['old_disputed'] == stats0['new_disputed'], 'water balance')
        save(out/'water.json',dict(bodies=records,rejected=old['rejected'],cells=stats0['new_water'],review=stats0))
        save(out/'materials.json',dict(frequencies=np.bincount(aft['cls'][aft['src']>0],minlength=8),
                road_direct=int(covered['direct'].sum()),unknown_observed=int(((aft['cls']==0)&(aft['src']==1)).sum())))
        coarse=load(base/'coarse.json')
        require(sha(out/'inventory.json')==coarse['inventory'] and sha(out/'solids.npz')==coarse['mesh_sha'],'object drift')
        coarse.update(height=sha(out/'land.npz'))
        if 'water_inputs' in coarse:
            coarse['water_inputs'] = water_state.materials_signature(covered)
        save(out/'coarse.json',coarse)
        floor_test(None,out)
        for name, expected in [('water',water),('land',aft),('materials',covered),('water_evidence',changes)]:
            with np.load(out/(name+'.npz'),allow_pickle=False) as written:
                require_same(expected,written,'written '+name)
        saved = dict(bodies=records, rejected=old['rejected'], cells=stats0['new_water'], review=stats0)
        require(same_record(load(out/'water.json'), saved), 'written water records')
        if mapped:
            _verify_links(root, dest)
            _verify_inputs(root, out, stats0)
            index = load(_observation_dir(root, tag)/'record.json')
            require(water_consensus.projection_binding(root) == index['binding'],
                    'water observations changed during write')
        water_survey.check_evidence(dest)
        save(dest/'surface.json',stats0)
        log('scene prepared',stats0['new_water'],'changed anchors retained in',root.name)


if __name__=='__main__':
    site,batch,tag,name=sys.argv[1:]
    run(path_for(site,batch),path_for(site,name),tag)
