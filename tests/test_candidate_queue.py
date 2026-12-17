from pathlib import Path

import numpy as np
import pytest
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.building import survey


def test_global_radio_flag_includes_unassigned_core_but_never_grants_an_edit():
    def row(c,b):
        return dict(core=c, building=b, gate='accepted' if b else 'reject:roof_fraction<0.1',
                    wall_m2=80, faces=2,radio=[dict(complete=True,glass_sensitive=True)])
    catalog=dict(candidates=[row(43,32),row(49,None)])
    assert [x['core'] for x in survey.order(catalog)]==[43,49]
    assert [x['core'] for x in survey.order(catalog,editable=True)]==[43]
    from types import SimpleNamespace
    b=SimpleNamespace(data={'building_instance_id':np.array([32,32,0,0])})
    with pytest.raises(ValueError):
        survey.select(b,catalog,'radio',1,None)
    assert survey.select(b,catalog,'radio',0,None)['core']==43


def test_unowned_edge_groups_never_merge_by_vertex_or_number_collision():
    from scratch.m4.building.intake import unseeded
    f=np.array([[0,1,2],[1,2,3],[3,4,5],[4,5,6],[5,6,7]])
    keys=unseeded(f,8,np.array([True,True,True,False,False]))
    assert keys.tolist()==[1,1,3,0,0]
    assert not unseeded(f,8,np.zeros(5,bool)).any()


def test_quarantine_is_local_and_unowned_radio_hits_are_not_dropped():
    from scratch.m4.building.intake import identities, crossings
    c=np.array([18,37,43,49,0,0]); b=np.array([15,0,32,0,0,0])
    u=np.array([0,0,0,0,5,0]); lab=np.array([1,1,1,1,1,3])
    out=identities(c,b,u,lab,[18],[37,49])
    assert out['working_official'].tolist()==[0,0,32,0,0,0]
    assert out['provisional_core'].tolist()==[0,37,0,49,0,0]
    assert out['class_for_review'].tolist()==[0,1,1,1,1,3]
    assert b[0]==15 and lab[0]==1
    links=[dict(band=3.2,second=480,support=401,robust={'glass':-21},
                crossings=[dict(face=i,layer='facade') for i in [3,4,5]])]
    hits=crossings(links,c,u,np.zeros(len(c),int))
    assert [h['ref'] for h in hits]==['C49','U5',None]
    assert all(h['global_glass'] for h in hits)
    links[0]['crossings'][0]['face']=-1
    with pytest.raises(ValueError):
        crossings(links,c,u,np.zeros(len(c),int))


def test_job_has_no_authority_over_unseen_walls_or_unverified_base():
    from scratch.m4.building.intake import reasons
    from scratch.m3.qa.surface_contract import PARTS
    s = dict(near_ground_edge_faces=0, passage={'clear':1,'missing_terrain':0},
             **{k:dict(geometry_m2=2,semantic_m2=2,both_m2=0,area_m2=4) for k in PARTS[1:]})
    why = reasons(s,'canopy_conflict',15)
    assert 'canopy_conflict' in why and 'foot' in why and 'clearance' in why
    assert all(k in why for k in PARTS[1:])
    assert 'unassigned' in reasons(s,'building_review',None)


def test_official_id_does_not_override_quarantine_or_swapped_membership():
    work=np.array([0,0,32,32]); owner=np.array([15,15,32,32])
    ok=dict(core=43,building=32,faces=2)
    survey.check_membership(ok,owner,work,[18])
    with pytest.raises(ValueError):
        survey.check_membership(dict(core=18,building=15,faces=2),owner,owner,[18])
    with pytest.raises(ValueError):
        survey.check_membership(ok,owner,np.roll(work,1),[18])
    with pytest.raises(ValueError):
        survey.check_membership(dict(core=49,building=None,faces=2),owner,work,[18])


def test_full_a_has_no_unguarded_path():
    with pytest.raises(ValueError,match='intake'):
        survey.guard({'provenance':{'region':'A'}},None,None,None,None,None)
    for region in ('L1', 'L2'):
        assert survey.guard({'provenance':{'region':region}},None,None,None,None,None) is None


@pytest.fixture
def review_inputs(tmp_path):
    from scratch.m3.qa import body_trial, surface_contract
    from scratch.m4.building import intake

    root = tmp_path
    catalog, queue, p0 = (root / k for k in ('catalog', 'queue', 'p0'))
    trial = root / 'trial.json'
    for folder in (root / 'product', catalog, queue, p0):
        folder.mkdir()
    publish(root / 'product/manifest.json', {'faces': 3})
    chosen = dict(core=43, building=32, faces=2)
    publish(catalog / 'catalog.json', dict(candidates=[chosen]))
    product = digest(root / 'product/manifest.json')
    cat = digest(catalog / 'catalog.json')
    owner = np.array([32, 32, 0])
    np.savez(queue / 'identities.npz', working_official=owner)
    np.savez(p0 / 'ground.npz', ground=[[1.]])
    np.savez(p0 / 'faces.npz', official=owner, core=[43, 43, 0])
    publish(p0 / 'complete.json', dict(product=product, catalog=cat,
            code=digest(Path(surface_contract.__file__)), inputs={'profiles': 'profile'},
            outputs={k: digest(p0 / k) for k in ('ground.npz', 'faces.npz')}))
    row = dict(core=43, official=32, trial='unchanged')
    publish(trial, dict(product=product, code=digest(Path(body_trial.__file__)),
                        profile='profile', flagged=[], review=[], rows=[row]))
    job = dict(core=43, official=32, role='unchanged', review=['foot'], automatic_edit=False)
    publish(queue / 'complete.json', dict(product=product, catalog=cat,
            code=digest(Path(intake.__file__)), survey_code=digest(Path(survey.__file__)),
            outputs={'identities.npz': digest(queue / 'identities.npz')},
            p0=digest(p0 / 'complete.json'), trial=digest(trial),
            quarantine=[], provisional=[], jobs=[job]))
    args = ({'provenance': {'region': 'A'}}, queue, root, catalog, chosen, owner)
    return args, p0, trial


def test_full_a_needs_current_reviews_even_with_valid_intake(review_inputs):
    args, p0, trial = review_inputs
    with pytest.raises(ValueError, match='p0|trial'):
        survey.guard(*args)
    for opts in (dict(p0=p0), dict(trial=trial)):
        with pytest.raises(ValueError, match='p0|trial'):
            survey.guard(*args, **opts)
    assert survey.guard(*args, p0=p0, trial=trial) == dict(
        receipt=digest(args[1] / 'complete.json'), p0=digest(p0 / 'complete.json'),
        restrictions=['foot'], automatic_edit=False)


@pytest.mark.parametrize('artifact', ['complete.json', 'trial.json', 'ground.npz', 'faces.npz'])
def test_guard_rejects_changed_review_or_evidence(review_inputs, artifact):
    args, p0, trial = review_inputs
    path = trial if artifact == 'trial.json' else p0 / artifact
    with path.open('ab') as f:
        f.write(b' ')
    with pytest.raises(ValueError):
        survey.guard(*args, p0=p0, trial=trial)


@pytest.mark.parametrize('key,change', [
    ('p0', {'code': 'obsolete'}), ('trial', {'code': 'obsolete'}),
    ('p0', {'product': 'other'}), ('p0', {'catalog': 'other'}),
    ('trial', {'product': 'other'}), ('trial', {'profile': 'other'}),
    ('trial', {'flagged': [43]}), ('trial', {'review': [43]}),
    ('trial', {'rows': [dict(core=43, official=32, trial='canopy_conflict')]}),
])
def test_guard_rechecks_current_review_even_with_refreshed_hash(review_inputs, key, change):
    args, p0, trial = review_inputs
    path = trial if key == 'trial' else p0 / 'complete.json'
    publish(path, dict(load_json(path), **change))
    receipt = args[1] / 'complete.json'
    publish(receipt, {**load_json(receipt), key: digest(path)})
    with pytest.raises(ValueError):
        survey.guard(*args, p0=p0, trial=trial)


@pytest.mark.parametrize('key', ['p0', 'trial'])
def test_guard_requires_both_the_receipt_hash_and_current_file(review_inputs, key):
    args, p0, trial = review_inputs
    receipt = args[1] / 'complete.json'
    report = load_json(receipt)
    publish(receipt, {k: v for k, v in report.items() if k != key})
    with pytest.raises(ValueError):
        survey.guard(*args, p0=p0, trial=trial)
    publish(receipt, report)
    (trial if key == 'trial' else p0 / 'complete.json').unlink()
    with pytest.raises(ValueError):
        survey.guard(*args, p0=p0, trial=trial)
