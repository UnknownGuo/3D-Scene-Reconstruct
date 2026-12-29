"""Independent ablation following measured slope continuity. Treat uncorroborated water as disputed,
keep the rejected masks, and never remove measured ground solely because of one segmenter."""
from continuity import *
import continuity
from scene_pipeline import water_state, water_survey
from scipy import ndimage as nd
from scene_pipeline.water_ledger import SHORE_CONTACT_M, SHORE_SPAN_M, check_body_ledger, check_partition
from scene_pipeline.water_regions import EDGE_CELLS, MIN_STABLE_SUPPORT, MODEL_SHARE, initial_water, voted_water
from scene_pipeline.water_shores import MIN_GROUPS, shore_evidence, visible_dry


def _verify_native(codes, ledger, expected, receipt, screened, *, assembly=False):
    """Rebuild W1 from the submitted vote plane before publishing a screen."""
    require(set(codes) == set(expected) and set(ledger) == set(receipt), 'W1 partition fields')
    for key, values in expected.items():
        require(values.dtype == codes[key].dtype and np.array_equal(values, codes[key], equal_nan=True),
                'W1 partition does not reproduce ' + key)
    # An initial shore cache is diagnostic, and is always recomputed below.
    # Earlier producers stored margin medians for an inferred water body.
    # On re-screen the actual opposed banks must match. Fitted display-only
    # slope statistics can differ across numerical libraries.
    ignore = {'points', 'tilt', 'vertical_span', 'residual'} if screened else {'shore', 'sectors'}

    if assembly and not screened:
        # The initial cache is itself delivered by the first assembly.
        ignore = set()

    def rows(items):
        return [{k:v for k, v in item.items() if k not in ignore} for item in items]

    for key, value in receipt.items():
        if key in ('bodies', 'rejected'):
            actual, value = rows(ledger[key]), rows(value)
            label = 'W1 evidence drift '
        else:
            actual, label = ledger[key], 'W1 receipt drift '
        same = fingerprint(actual) == fingerprint(value) if assembly else actual == value
        require(same, label + key)


OBSERVATIONS = ('grid.npz', 'plane.npz', 'semantic_votes.npz', 'evidence.json', 'domain.json')


def _screen_plan(root):
    src = load(root/'source.json')
    require(fingerprint(src['files']) == src['digest'], 'source drift')
    return dict(
        parent=str(root), source=src['digest'], pilot=sha(root/'assembly/Scene.blend'),
        surface=sha(X/'continuity.py'), guard=sha(__file__),
        ledger=sha(X/'scene_pipeline/water_ledger.py'), regions=sha(X/'scene_pipeline/water_regions.py'),
        shores=sha(X/'scene_pipeline/water_shores.py'), crests=sha(X/'scene_pipeline/water_crests.py'),
        paths=sha(X/'scene_pipeline/water_paths.py'),
        channels=sha(X/'scene_pipeline/water_channels.py'),
        purpose='Development after baseline. Identical cameras, depths, scores. No query images.')


def _direct(link, parent):
    return link.is_symlink() and link.parent/link.readlink() == parent


def _observations(folder):
    """Rule out dangling, empty or inaccessible sources before making any links."""
    for key in OBSERVATIONS:
        path = folder/key
        try:
            require(path.is_file(), 'missing water observation ' + key)
            with path.open('rb') as file:
                require(file.read(1), 'empty water observation ' + key)
        except OSError as exc:
            raise ValueError('unreadable water observation ' + key) from exc


def _screened_map(folder, *, owners=None):
    """Trace both the water producer and any observations it borrowed.

    A screen owns a new water layer. It retains five links into the prior
    batch, which can itself have inherited the whole map. W2 records the
    same chain checked by the assembly and screening entry points.
    """
    seen = set()
    screened = False
    while True:
        root = folder.parent
        require(root not in seen and root.resolve() == root, 'invalid water map chain')
        seen.add(root)
        variant = root/'variant.json'
        require(not variant.is_symlink(), 'unverified water map record')
        if not variant.exists():
            require(not folder.is_symlink(), 'unverified inherited water map')
            require(not any((folder/k).is_symlink() for k in OBSERVATIONS),
                    'missing observation owner')
            if screened:
                _observations(folder)
            return screened
        plan, digest = water_state.read_layer(variant)
        require(isinstance(plan, dict), 'invalid water map record')
        if owners is not None:
            owners[root.name] = digest
        if 'guard' in plan:
            require(plan['guard'] == sha(__file__), 'changed water guard')
            if 'surface' in plan:
                require(plan['surface'] == sha(continuity.__file__), 'changed terrain support')
            require(not folder.is_symlink(), 'screened batch must own its water map')
            require(not any((folder/k).is_symlink() for k in ('water.npz', 'water.json')),
                    'linked water layer')
            # A self-contained screen has no upstream observations to follow.
            if not ({'source', 'pilot'} & plan.keys()
                    or any((folder/k).is_symlink() for k in OBSERVATIONS)):
                return True
            screened = True
        else:
            require(plan.get('code') == sha(continuity.__file__), 'unverified inherited water map')
        name = plan.get('parent')
        require(type(name) is str and name, 'unverified inherited water map')
        parent = root.parent/name
        require(parent.parent == root.parent and parent.is_dir() and parent.resolve() == parent,
                'foreign inherited water map')
        if 'guard' in plan:
            require(all(_direct(folder/k, parent/'map'/k) for k in OBSERVATIONS),
                    'changed observation chain')
            require(plan == _screen_plan(parent), 'changed screen inputs')
        else:
            require(_direct(folder, parent/'map'), 'foreign inherited water map')
            if {'source', 'baseline'} & plan.keys() or (parent/'assembly/Scene.blend').is_file():
                require(plan.get('source') == load(parent/'source.json')['digest']
                        and plan.get('baseline') == sha(parent/'assembly/Scene.blend'),
                        'changed continuous surface inputs')
        folder = parent/'map'


def verify_assembly_water(folder):
    """A directly invoked first or screened assembly must consume the W1 for this map."""
    screened = _screened_map(folder)
    codes = arrays(folder/'water.npz')
    ledger = load(folder/'water.json')
    check_body_ledger(codes, ledger.get('bodies'), ledger.get('cells'), 'assembly')

    plane = arrays(folder/'plane.npz')
    candidate = voted_water(plane['v'])
    history = check_partition(codes, ledger, candidate)
    require(history, 'unversioned water map')

    raw, initial = initial_water(plane)
    if screened:
        raw, initial = _screen(raw, initial, plane, candidate, history)
    _verify_native(codes, ledger, raw, initial, screened, assembly=True)
    return screened


def screen(codes, log0, p):
    check_body_ledger(codes, log0.get('bodies'), log0.get('cells'), 'before screen')
    candidate = voted_water(p['v'])
    history = check_partition(codes, log0, candidate)
    if history:
        raw, receipt = initial_water(p)
        if 'disputed' in codes:
            approved, ledger = _screen(raw, receipt, p, candidate, history)
            _verify_native(codes, log0, approved, ledger, True)
            return approved, ledger
        _verify_native(codes, log0, raw, receipt, False)
    return _screen(codes, log0, p, candidate, history)


def _screen(codes, log0, p, candidate, history):
    ans={k:v.copy() for k,v in codes.items()}
    discarded=np.zeros(codes['w'].shape,bool)
    records=[];weak=[]
    previous = codes.get('disputed', np.zeros_like(discarded))
    require(previous.dtype == bool and previous.shape == discarded.shape
            and not (previous & (codes['w'] > 0)).any()
            and int(previous.sum()) == log0.get('disputed_cells', 0)
            and log0.get('before', log0['cells']) == log0['cells'] + int(previous.sum()),
            'invalid disputed water history')
    measured = p['good'] & np.isfinite(p['z'])
    exterior = ~candidate & (codes['w'] == 0)
    if 'barrier' in codes:
        blocked = codes['barrier']
        require(blocked.dtype.kind == 'b' and blocked.shape == exterior.shape
                and not np.any(blocked & (codes['w'] > 0)), 'invalid water barrier')
        exterior &= ~blocked
    dry = visible_dry(measured, candidate, p['v']) & exterior & ~previous
    reproduced = None
    # Before the producer supplied a candidate ledger, hand-carried
    # locked bodies had no votes or geometric support record at all.
    legacy = ('barrier' not in codes and 'candidates' not in log0 and not candidate.any()
              and all('inside_support' not in r and 'shore' not in r for r in log0['bodies']))
    for entry in log0['bodies']:
        idx=entry['id'];used=codes['body']==idx
        expected = {'temporary': 4, 'inferred': 2}.get(entry.get('source'))
        require(expected is not None and np.all(codes['w'][used] == expected),
                'water source mismatch ' + str(idx))
        y,x=np.where(used & measured)
        record=dict(entry)
        if len(x)>=12:
            D=np.stack([.5*(x-x.mean()),.5*(y-y.mean()),np.ones(len(x))],1)
            Y=p['z'][y,x].astype(float);a=np.linalg.lstsq(D,Y,rcond=None)[0]
            plane=D@a;record.update(tilt=np.linalg.norm(a[:2]),vertical_span=float(np.ptp(plane)),points=len(x),residual=stats(abs(plane-Y)))
        first, second = (p['v'][..., i][used] >= 2 for i in (6, 7))
        double = first & second
        # Recompute from the actual component and its plane. A cached
        # count or plausible sector heights can never create a new pair.
        cached = np.asarray(entry.get('sectors'))
        require(cached.ndim == 1 and cached.dtype.kind in 'iuf' and np.isfinite(cached).all(),
                'invalid shore sectors ' + str(idx))
        bounds = nd.find_objects(used, max_label=1)[0]
        box = tuple(slice(max(0, sl.start-EDGE_CELLS), sl.stop+EDGE_CELLS) for sl in bounds)
        area = used[box]
        require(nd.label(area)[1] == 1, 'disconnected water body ' + str(idx))
        shore, sectors = shore_evidence(area, dry[box], p['z'][box].astype(float),
                                        entry['level'], area | exterior[box], measured[box])
        level_evidence = bool(shore['pairs'])
        if entry['source'] == 'inferred' and not (legacy and not cached.size):
            # Pre-upgrade records serialized the old margin medians. They
            # must still match the plane and pass the new geometric test.
            expected_levels = sectors if 'shore' in entry else shore['margin_medians']
            require(level_evidence and cached.size >= MIN_GROUPS
                    and np.array_equal(cached, expected_levels),
                    'invalid stable shore ' + str(idx))
            inside = entry.get('inside_support')
            if not history:
                # An unversioned inferred body needs the same measurements
                # and support to remain displayable. No new W2 grant.
                if reproduced is None:
                    recreated, report = initial_water(p)
                    reproduced = {b['id']: b for b in report['bodies']}
                keys = np.unique(recreated['body'][used])
                require(len(keys) == 1 and keys[0] in reproduced
                        and np.array_equal(recreated['body'] == keys[0], used),
                        'stable interior changed')
                evidence = reproduced[keys[0]]
                require(evidence['source'] == 'inferred' and evidence['inside_support'] == inside
                        and np.array_equal(recreated['level'][used], codes['level'][used]),
                        'stable interior level or count changed')
            require(type(inside) is int and MIN_STABLE_SUPPORT <= inside <= len(x)
                    and first.mean() > MODEL_SHARE and second.mean() > MODEL_SHARE,
                    'invalid stable water support ' + str(idx))
        both=int(double.sum())>=max(4,int(np.ceil(.15*entry['cells'])))
        record.update(coincident=int(double.sum()), consistent_shore=level_evidence,
                      shore=shore, sectors=sectors)
        if entry['source']=='temporary' and not (level_evidence or both):
            # Legacy adjacent extensions may be retained as *temporary*
            # beside an equal locked level. They do not witness opposition.
            adjacent = nd.binary_dilation(area) & (codes['w'][box] == 2)
            if (legacy and len(x) == entry['cells'] and cached.size >= MIN_GROUPS
                    and np.ptp(cached) <= SHORE_SPAN_M
                    and np.all(np.abs(cached - entry['level']) < SHORE_CONTACT_M)
                    and adjacent.any() and np.all(codes['level'][box][adjacent] == entry['level'])):
                records.append(dict(record, legacy_extension=True))
                continue
            weak.append(dict(record,reason='no corroborated water or opposing shores'))
            discarded|=used
        else:records.append(record)
    ans['w'][discarded]=0;ans['level'][discarded]=np.nan;ans['body'][discarded]=0
    ans['un']|=discarded&~p['good']
    ans['disputed']=previous | discarded
    prior=codes['w']==2
    require(np.all(ans['w'][prior]==2) and np.array_equal(ans['level'][prior],codes['level'][prior]),'previous stable water changed')
    total = int((ans['w'] > 0).sum())
    check_body_ledger(ans, records, total, 'after screen')
    receipt = dict(bodies=records, rejected=log0['rejected'] + weak, cells=total,
                   disputed_cells=int(ans['disputed'].sum()), before=log0.get('before', log0['cells']),
                   **history)
    check_partition(ans, receipt, candidate)
    return ans, receipt


def copy_inputs(root,newroot):
    require(root!=newroot and not (newroot/'freeze.json').exists() and not (newroot/'evaluation').exists(),'invalid new run')
    require((root/'assembly/qa.json').exists(),'missing first assembly')
    plan = _screen_plan(root)
    _observations(root/'map')
    paths=['source.json','alignment.json','matches.db','dense_plan.json','depth.json','fusion.json','undistorted.json','semantic.json','models.json','matches.json','features.json','mvs','photos','sparse','metric','masks','geometry']
    for item in paths:
        d=newroot/item
        if not d.is_symlink():
            require(not d.exists(),'nonempty destination');d.symlink_to(root/item)
        require(d.resolve()==(root/item).resolve(),'foreign processing version')
    if (newroot/'variant.json').is_file():require(load(newroot/'variant.json')==plan,'new settings require a fresh run')
    else:save(newroot/'variant.json',plan)
    d=newroot/'map'
    require(not d.is_symlink(),'protect initial masks')
    d.mkdir(exist_ok=True)
    for item in OBSERVATIONS:
        src=root/'map'/item;dest=d/item
        if not dest.is_symlink() and not dest.exists():
            dest.symlink_to(src)
        require(_direct(dest, src), 'changed evidence')


def operate(root,newroot):
    water_survey.check_evidence(root)
    water_survey.check_evidence(newroot)
    # Verify the source before creating links or a derived scene.
    # A re-screen also consumes the parent's original observations.
    # Reproducible vote arrays alone do not identify their owning chain.
    screened = _screened_map(root/'map')
    old = arrays(root/'map/water.npz')
    require(screened == ('disputed' in old), 'water screen stage mismatch')
    ledger = load(root/'map/water.json')
    require('partition' in ledger, 'W1 publication needs a versioned partition')
    codes, info = screen(old, ledger, arrays(root/'map/plane.npz'))
    copy_inputs(root,newroot)
    q = Scene(newroot, check=False)
    persist(q.out/'water.npz',**codes);save(q.out/'water.json',info)
    log('water gate',info['before'],info['cells'],info['disputed_cells'])
    out = builders.build(q, scope_fn=updated)
    builders.geometry(q, out)
    before=arrays(root/'assembly/land.npz');now=arrays(out/'land.npz')
    check=np.isin(before['src'],[1,3])
    require(np.array_equal(now['h'][check],before['h'][check]) and np.array_equal(now['src'][check],before['src'][check]),'previous ground changed')
    require(not np.any((now['w']>0)&(now['src']>0)),'land-water collision')
    report=dict(locked=int(check.sum()),observed_delta=int(np.isin(now['src'],[1,3]).sum()-check.sum()),prior=load(root/'assembly/coarse.json')['visible'],after=load(out/'coarse.json')['visible'],disputed=int(codes['disputed'].sum()))
    save(out/'delta.json',report)
    log('variant',report)
if __name__=='__main__':
    root=path_for(*sys.argv[1:3]);newroot=path_for(sys.argv[1],sys.argv[3])
    with exclusive(newroot,'variant'):operate(root,newroot)
