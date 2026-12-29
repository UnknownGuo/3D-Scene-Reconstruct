"""Independently check a reopened coarse scene and its supporting observations."""
from coreio import *
from observation import arrays
from scene_pipeline.water_state import read_layer, materials_signature, quality, QUALITY
from scipy import ndimage as nd

import water_review as review


def check_levels(level, delta):
    a, c, target = (delta[k] for k in ('add', 'adjust', 'plane'))
    require(a.shape == c.shape == target.shape == level.shape and a.dtype == c.dtype == bool
            and level.dtype.kind == target.dtype.kind == 'f' and not (a & c).any(),
            'invalid level evidence')
    used = a | c
    require(np.isfinite(target[used]).all() and np.isfinite(level[used]).all()
            and np.array_equal(level[used], target[used]), 'wrong provisional level')


def road_history(root, direct):
    """Independently reconstruct the union from the actual material layers."""
    road = direct.copy()
    seen = set()
    while (root/'structure.json').is_file():
        require(root not in seen, 'cyclic road history')
        seen.add(root)
        record = load(root/'structure.json')
        parent = root.parent/record['parent']
        require(parent.parent == root.parent and parent == parent.resolve(), 'invalid road history')
        if record['applied']:
            previous = arrays(parent/'assembly/materials.npz')['direct']
            require(previous.dtype == bool and previous.shape == road.shape, 'invalid former road')
            road[previous] = True
        root = parent
    return road


def check_occupants(built, solid, a, b):
    require(not np.any(built & (a | b)),'new overlap with building')
    require(not np.any(solid & (a | b)), 'changed surface at protected object')


def replay(root, out, proof, delta, new, materials):
    require(not delta['adjust'].any(), 'adjustment disabled')
    expected, items, ref, parts, raw = review.plan(root, proof['tag'], for_write=True)
    require(ref == proof['record'] and review.same_record(items, proof['detail']), 'observation ledger changed')
    review.require_same(expected, delta, 'unreproducible water decision')
    a, w, p, g, mat = parts
    land, water, covered = review.update(a,w,mat,p,g,arrays(out/'semantic_votes.npz'),expected)
    old = load(root/'assembly/water.json')
    rows = review.body_records(w,old,water,expected,items,raw['groups'])
    actual, water_sha = read_layer(out/'water.npz')
    ledger, ledger_sha = read_layer(out/'water.json')
    review.check_body_ledger(actual, ledger['bodies'], ledger['cells'], 'reopened')
    review.require_same(water, actual, 'reopened water')
    review.require_same(land, new, 'reopened land')
    review.require_same(covered, materials, 'reopened materials')
    expected_book = dict(review=proof, bodies=rows, cells=proof['new_water'], rejected=old['rejected'])
    require(review.same_record(ledger, expected_book), 'reopened pool records changed')
    require(review.same_record(proof.get('authorization'), review.authorization(old)), 'water authorization changed')
    totals = dict(**{'old_'+k:v for k, v in review.counts(a, w).items()},
                  **{'new_'+k:v for k, v in review.counts(new, actual).items()},
                  direct_preserved=int(mat['direct'].sum()),former_ground=int(delta['prior_anchor'].sum()),
                  retained_ground=int(np.isin(new['src'],[1,3]).sum()),added=int(delta['add'].sum()),
                  returned_bed=int(delta['retire'].sum()),shifted=int(delta['adjust'].sum()))
    require(all(type(proof.get(k)) is int and proof[k] == n for k, n in totals.items()),
            'water audit counts')
    return {'water.npz':water_sha, 'water.json':ledger_sha}


def _seal(parent, out, proof, source, checked):
    # Re-read the short approval manifest after verification. Never
    # grant a replacement file the authority of the object just replayed.
    bound = review.artifacts(out)
    if 'inputs' in proof:
        require('survey' in bound, 'missing water survey')
        review._verify_inputs(parent, out, proof)
    for name, digest in checked.items():
        path = out.parent/name if '/' in name else out/name
        require(bound.get(name) == digest == sha(path), 'water check changed ' + name)
    require(sha(out.parent/'surface.json') == source, 'water proof changed during inspection')
    return bound


def inspect(site,parent,child):
    r=path_for(site,parent);q=path_for(site,child)
    base=r/'assembly';out=q/'assembly'
    proof, source = read_layer(q/'surface.json')
    require(proof['parent']==parent and proof['parent_sha']==sha(base/'Scene.blend'),'parent changed')
    require(proof['code']==sha(X/'water_review.py'), 'revision changed')
    require(proof.get('ledger') == sha(X/'scene_pipeline/water_ledger.py'), 'water ledger revision changed')
    for k in ['inventory.json','solids.npz','domain.json','grid.npz','plane.npz','semantic_votes.npz','evidence.json',
              'vehicle_audit.json','buildings.json','built.npy','trees.json','vehicles.json','facades.json']:
        require(sha(base/k)==sha(out/k),'unrelated change '+k)
    old, oldm = arrays(base/'land.npz'), arrays(base/'materials.npz')
    new, height = read_layer(out/'land.npz')
    newm, material = read_layer(out/'materials.npz')
    d, evidence = read_layer(out/'water_evidence.npz')
    require(proof['evidence'] == evidence, 'revision changed')
    check_levels(new['level'],d)
    coarse, receipt = read_layer(out/'coarse.json')
    expected = dict(load(base/'coarse.json'), height=height)
    if 'water_inputs' in expected:
        expected['water_inputs'] = materials_signature(newm)
    require(review.same_record(coarse, expected), 'reopened assembly changed')
    checked = replay(r,out,proof,d,new,newm)
    checked.update({'land.npz':height, 'materials.npz':material, 'water_evidence.npz':evidence,
                    'assembly/coarse.json':receipt})
    a,b,c=d['add'],d['retire'],d['adjust']
    require(np.array_equal((new['w']>0)&(old['w']==0),a),'unexpected water gain')
    require(np.array_equal((new['w']==0)&(old['w']>0),b),'unexpected water loss')
    require(np.all(new['w'][a]==4) and np.all(old['w'][b]==4),'stable level changed')
    require(np.all(old['w'][c]==4) and np.all(new['w'][c]==4),'adjustment provenance')
    stable=old['w']==2
    require(np.array_equal(new['w']==2,stable) and np.array_equal(new['level'][stable],old['level'][stable]),'protected water changed')
    ext=~(a|b|c)
    for k in ['level','cls','src','w','a','h','ambig']:
        require(np.array_equal(new[k][ext],old[k][ext],equal_nan=True),'unrelated grid change '+k)
    road = road_history(r, oldm['direct'])
    late = d.get('late_protection', False)
    require(np.array_equal(road, newm['direct'] | late) and not np.any(newm['direct'] & late)
            and not np.any((a|b|c)&road), 'changed road support')
    obs=np.isin(new['src'],[1,3]);displaced=np.isin(old['src'],[1,3])&~obs
    require(np.array_equal(displaced,d['prior_anchor']) and np.all(a[displaced]),'unaccounted anchor')
    require(np.array_equal(new['h'][obs],old['h'][obs]) and not ((new['w']>0)&(new['src']>0)).any(),'ground drift or duplicate surface')
    require(np.all(new['src'][b]==4) and np.isfinite(new['h'][b]).all() and np.all(new['level'][a]==d['plane'][a]),'wrong provisional surface')
    require(np.all(d['observations'][a]>=8) and np.all(5*d['wet'][a]>=3*d['observations'][a]) and
            np.all(d['directions'][a]>=3) and np.all(d['auxiliary'][a]>=3) and np.all(d['detector'][a]>=3),'unsupported extension')
    check_occupants(np.load(out/'built.npy'), d['solid'], a, b)
    o, life, prior = quality(r, proof['parent_sha'], old)
    if 'inputs' in proof:
        require(proof['inputs'].get('quality') == prior, 'parent quality changed')
    z, after, reports = quality(q, sha(out/'Scene.blend'), new)
    checked.update(reports)
    checked['assembly/Scene.blend'] = z['sha']
    for k in ['summary','contact','missing','tree_base_open_or_gt40']:
        require(z[k]==o[k],'reopened object drift '+k)
    require(after['visible']==life['visible'],'visibility')
    for k in QUALITY:
        require(after[k]<=life[k],'regression '+k)
    def open_interior(x):
        used=(x['w']>0)|(x['src']>0)
        missing=nd.binary_fill_holes(used)&~used
        labels,n=nd.label(missing)
        return dict(unresolved=int(x['ambig'].sum()),internal=int(missing.sum()),largest=int(max(np.bincount(labels.ravel())[1:],default=0)))
    gaps=list(map(open_interior,[old,new]))
    require(gaps[1]['internal']<=gaps[0]['internal'],'new interior hole')
    report=dict(when=stamp(),site=site,parent=parent,child=child,sha=z['sha'],visible=after['visible'],holes=gaps,
                stable_water=int(stable.sum()),provisional=int((new['w']==4).sum()),road_protected=int(road.sum()),
                same_solids=True,identical_contacts=True,retained_ground=int(obs.sum()),removed_anchors=int(displaced.sum()),
                areas_m2=dict(new_water=.25*a.sum(),bed=.25*b.sum()),source=source,checker=sha(__file__))
    report['artifacts'] = _seal(r, out, proof, source, checked)
    save(q/'diagnostics/water_checked.json',report)
    log('water and terrain',gaps,'objects',after['visible'],'sha',z['sha'])
if __name__=='__main__':inspect(*sys.argv[1:])
