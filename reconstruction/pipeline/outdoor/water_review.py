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
from scene_pipeline.water_regions import CROSS, MIN_CELLS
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


def characterize(group,plane,grid,evidence):
    valid=group&plane['good']&np.isfinite(plane['z'])
    y,x=np.where(valid)
    if len(x)<24:return None
    z=plane['z'][valid]
    design=np.stack([.5*(x-x.mean()),.5*(y-y.mean()),np.ones(len(x))],axis=1)
    ab=np.linalg.lstsq(design,z,rcond=None)[0]
    span=float(np.ptp(design@ab))
    dense=valid&(grid['num']>=12)&(grid['agree']>=12)
    return dict(area=int(group.sum()),coverage=float(valid.sum()/group.sum()),
                dense=float(dense.sum()/group.sum()),tilt=float(np.linalg.norm(ab[:2])),
                span=span,median=float(np.median(z)),p90=float(np.percentile(abs(z-design@ab),90)),
                cross_support=float(np.median(evidence['auxiliary'][group]/np.maximum(1,evidence['observations'][group]))))


def solid_bed(features,stable):
    return features is not None and not stable and features['dense']>.80 and features['tilt']>.06 and \
        features['span']>.7 and features['p90']<.45 and features['cross_support']<.10


def active_solid(out):
    blocked=np.load(out/'built.npy').astype(bool)
    # Buffer actual vehicle geometry and wheel coordinates. A constant radius is unreliable
    # for mixed sizes and poses. Include candidate vehicles and all tree stem locations.
    assets={}
    for t in load(out/'inventory.json'):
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


def grow(seed,domain,ok,block):
    # A vetoed strip must not seed a flood or pool the size of the two sides.
    keep=seed&domain&~block
    components,_=nd.label(keep, CROSS)
    enough=np.bincount(components.ravel())[components]>=MIN_CELLS
    start=keep&enough&ok
    allow=domain&ok&~block&~seed
    return nd.binary_propagation(start,CROSS,mask=start|allow)&allow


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
        require(np.array_equal(a['ambig'], w['un']), 'different disputed water records')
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


def classify(a,w,p,g,direct,blocked,raw,report):
    old=a['w']>0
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
    for ref in report['groups']:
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
        # Neighbouring proposals are never samples of this pool's bed.
        features=characterize(seed,p,g,ev)
        item['profile']=features
        if solid_bed(features,ref['stable']):
            # Require repeated, explicit dry observations. Missing rays or
            # water votes on a different pool cannot establish dry ground.
            if (p['good'][seed].all() and np.isfinite(p['z'][seed]).all()
                    and not excluded[seed].any() and ev['dry_bed'][seed].all()):
                bed|=seed
                item.update(action='withdraw sloping temporary surface',withdraw=int(seed.sum()))
            else:
                item['action']='no bed support'
            continue
        if features is None or features['tilt']>.05 or abs(features['median']-h)>1.0:
            item['action']='insufficient near-level evidence'
            continue
        growth=grow(seed,part,ev['clear'],dry)
        if not growth.any():
            item['action']='no corroborated extension'
            continue
        add|=growth
        item.update(action='join repeated water observations',add=int(growth.sum()),
                    previous_anchor=int((growth&observations).sum()),previous_gap=int((growth&a['ambig']).sum()),
                    minimum_directions=int(ev['directions'][growth].min()),
                    weakest_fraction=float(np.min(ev['wet'][growth]/ev['observations'][growth])))
    require(not (add&(old|excluded|~ev['clear'])).any(),'unapproved addition')
    require(not (bed&((a['w']!=4)|excluded)).any(),'changed stable water')
    # Reprojection at a W1 level supplies no independent estimate of a
    # different height. Preserve the adjust channel for readback validation.
    return dict(add=add,retire=bed,adjust=np.zeros_like(old),prior_anchor=observations&add,
                groups=groups,**ev),results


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


def artifacts(out):
    return {key:sha(out/key) for key in ('water.npz','water.json','land.npz','materials.npz',
                                          'water_evidence.npz','plane.npz','grid.npz')}


def require_same(expected, actual, label):
    require(set(expected) == set(actual), label + ' fields')
    for key, value in expected.items():
        require(value.dtype == actual[key].dtype
                and np.array_equal(value, actual[key], equal_nan=True), label + ' ' + key)


def check_assembly(root):
    """Accept an identical map or the documented, reproducible grade derivation."""
    base, source = root/'assembly', root/'map'
    for name in ('grid.npz', 'water.npz', 'water.json'):
        require(sha(source/name) == sha(base/name), 'assembly changed ' + name)
    if sha(source/'plane.npz') == sha(base/'plane.npz'):
        return
    domain = load(base/'domain.json')
    require(domain['plane'] == sha(base/'plane.npz'), 'unbound assembly plane')
    corrected, changes = lower_under_roofs(arrays(source/'grid.npz'), arrays(source/'plane.npz'))
    # The assembly writer serializes each fitted slope vector as a JSON array.
    stored = [dict(row, slope=conv(row['slope'])) for row in changes]
    require(stored == domain.get('roof_guard'), 'assembly grade provenance')
    require_same(corrected, arrays(base/'plane.npz'), 'assembly derivation')


def check_screen(water, ledger, plane):
    """A raw projection can be studied but may not authorize a screened edit."""
    from water_guard import screen
    require('disputed' in water and 'disputed_cells' in ledger and 'before' in ledger,
            'water review requires a screened parent')
    from scene_pipeline.water_regions import initial_water, voted_water
    require(not ((water['w'] > 0) & ~voted_water(plane['v'])).any(),
            'stale parent water observations')
    # Native W1 rows carry the interior estimate. Rebuild even rejected
    # pools to catch a displaced veto with the same total area.
    provenance_fields = {'inside_support','edge_support','positive_views','sam2','ade2','height_fit'}
    native = 'partition' in ledger or 'rejection' in water or 'initial_body' in water
    if native or ledger['disputed_cells'] or any(provenance_fields.intersection(row) for row in ledger['bodies']):
        initial, records = initial_water(plane)
        rebuilt, receipt = screen(initial, records, plane)
        require_same(rebuilt, water, 'water parent does not reproduce')
        for key in ('partition', 'candidates', 'blocked', 'before', 'rejected'):
            require(receipt.get(key) == ledger.get(key), 'parent W1 ledger drift ' + key)
        # Fitted descriptive statistics are not authorization inputs. Check
        # the actual per-body observations, elevations and source identities.
        def evidence_rows(doc):
            fields = provenance_fields | {'level','source','cells','shore','sectors',
                                          'coincident','consistent_shore'}
            return {r['id']:{key:r.get(key) for key in fields} for r in doc['bodies']}
        require(evidence_rows(receipt) == evidence_rows(ledger), 'parent body evidence drift')
    approved, evidence = screen(water, ledger, plane)
    require_same(approved, water, 'parent failed repeated screen')
    require(evidence['cells'] == ledger['cells'], 'screened water changed')


def check_projection(root, raw, index):
    """Rebuild the exact per-body domains before trusting projected votes."""
    source = root/'map'
    water = arrays(source/'water.npz')
    counts = {}
    plane = arrays(source/'plane.npz')
    check_screen(water, load(source/'water.json'), plane)
    groups, z, refs = water_consensus.footprint(plane, water, audit=counts)
    require(index['groups'] == refs and index.get('accounting') == counts
            and np.array_equal(raw['groups'], groups) and np.array_equal(raw['level'], z, equal_nan=True),
            'stale water footprint')
    check_vote_packet(groups.shape, raw)
    require(index.get('pools') == water_consensus.pool_observations(groups,refs,raw),
            'observation assignment changed')
    views = index['views']
    names = [row[0] for row in views]
    model = {row['name'] for row in load(root/'source.json')['files'] if row['role']=='model'}
    registered = set(load(root/'undistorted.json')['images'])
    require(len(names) == len(set(names)) and set(names) <= (model & registered), 'invalid observation views')
    require(all(len(row) == 4 and all(type(n) is int for n in row[1:])
                and 0 <= row[3] <= row[2] <= row[1] <= len(raw['indices']) for row in views),
            'invalid observation totals')
    require([sum(row[k] for row in views) for k in (1,2,3)] == raw['count'][:,:3].sum(axis=0).tolist()
            and np.all(raw['count'][:,0] <= len(names)), 'observation counts not bound to cameras')


def provenance(root,tag):
    path_for(root.parent.name,tag)
    where=X/'checks'/root.parent.name/tag
    require(where.resolve()==where,'invalid evidence path')
    index=load(where/'record.json')
    origin=path_for(root.parent.name,index['run'])
    require(index['site']==root.parent.name and water_consensus.projection_binding(origin)==index['binding']
            and water_consensus.projection_binding(root)==index['binding'],'sources changed')
    require(sha(where/'observation.npz')==index['data'] and sha(water_consensus.__file__)==index['driver']
            and index.get('drivers')==water_consensus.drivers(),'projection changed')
    require(index['contract']==sha(X/'SURFACE_REVIEW.md'),'protocol drift')
    check_assembly(root)
    raw=arrays(where/'observation.npz')
    check_projection(root,raw,index)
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
    for item in items:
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
    rows = list(records.values())
    check_body_ledger(water,rows,int((water['w']>0).sum()),'child')
    return rows


def plan(root,tag):
    r=root/'assembly'
    raw,proof,ref=provenance(root,tag)
    a,w,p,g,mat=[arrays(r/(n+'.npz')) for n in ['land','water','plane','grid','materials']]
    logbook=load(r/'water.json')
    check_body_ledger(w,logbook['bodies'],logbook['cells'],'plan')
    delta,items=classify(a,w,p,g,mat['direct'],active_solid(r),raw,proof)
    log(root.parent.name,[(v['group'],v['action'],v['before'],v['add'],v['withdraw'],v['shift']) for v in items])
    return delta,items,ref,(a,w,p,g,mat),raw


def run(root,dest,tag):
    require(not dest.exists(),'new output directory required')
    mutable(dest)
    changes,items,ref,parts,raw=plan(root,tag)
    base=root/'assembly'
    a,w,p,g,mat=parts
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
                    detail=items,old_water=int((a['w']>0).sum()),old_disputed=int(a['ambig'].sum()),
                    new_water=int((aft['w']>0).sum()),new_disputed=int(aft['ambig'].sum()),
                    added=int(primary.sum()),returned_bed=int(bed.sum()),shifted=int(changes['adjust'].sum()),
                    former_ground=int(changes['prior_anchor'].sum()),retained_ground=int(np.isin(aft['src'],[1,3]).sum()),
                    direct_preserved=int(covered['direct'].sum()),evidence=sha(out/'water_evidence.npz'))
        save(out/'water.json',dict(bodies=records,rejected=old['rejected'],cells=stats0['new_water'],review=stats0))
        save(out/'materials.json',dict(frequencies=np.bincount(aft['cls'][aft['src']>0],minlength=8),
                road_direct=int(covered['direct'].sum()),unknown_observed=int(((aft['cls']==0)&(aft['src']==1)).sum())))
        coarse=load(base/'coarse.json')
        require(sha(out/'inventory.json')==coarse['inventory'] and sha(out/'solids.npz')==coarse['mesh_sha'],'object drift')
        coarse.update(height=sha(out/'land.npz'))
        save(out/'coarse.json',coarse)
        floor_test(None,out)
        for name, expected in [('water',water),('land',aft),('materials',covered),('water_evidence',changes)]:
            with np.load(out/(name+'.npz'),allow_pickle=False) as written:
                require_same(expected,written,'written '+name)
        require(load(out/'water.json')==dict(bodies=records,rejected=old['rejected'],
                                           cells=stats0['new_water'],review=stats0),'written water records')
        save(dest/'surface.json',stats0)
        log('scene prepared',stats0['new_water'],'changed anchors retained in',root.name)


if __name__=='__main__':
    site,batch,tag,name=sys.argv[1:]
    run(path_for(site,batch),path_for(site,name),tag)
