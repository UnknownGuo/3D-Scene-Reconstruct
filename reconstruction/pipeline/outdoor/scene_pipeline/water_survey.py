"""Keep the measured grid consumed by water voting tied to its source survey."""
from hashlib import sha256
from io import BytesIO

import numpy as np

from coreio import fingerprint, load, require, sha


# Written only by the mapped assembly. Older V5 operators could silently
# replace grid votes with a local archive, even on an otherwise exact copy.
GRID_VOTES = 'grid.npz:vote/v1'


def reject_legacy_evidence(folder):
    """The mapped V5 operators never opt into the standalone V5 archive."""
    try:
        (folder/'evidence.npz').lstat()
    except FileNotFoundError:
        return False
    raise ValueError('unbound V5 evidence in ' + folder.name)


def check_evidence(root):
    for name in ('base', 'assembly'):
        reject_legacy_evidence(root/name)


def inputs(root, *, extent=True):
    """The geometry producer has already checked this fusion and its depth inputs."""
    names = ['fusion.json', 'depth.json', 'undistorted.json', 'alignment.json',
             'source.json', 'dense_plan.json']
    if extent:
        names.append('geometry/extent.json')
    return {name:sha(root/name) for name in names}



def summary(data, views):
    return dict(views=views, cells=data['good'].size, D2=int((data['cnt'] >= 2).sum()),
                points=int((data['num'] > 0).sum()), valid=int(data['good'].sum()),
                observed=int(data['e'].sum()))


def _checked(root, digest):
    path = root/'geometry/survey.json'
    require(path.is_file(), 'missing measured grid receipt')
    survey = load(path)
    require(survey.get('cloud') == digest and survey.get('inputs') == inputs(root),
            'measured grid or survey inputs changed')
    return survey


def read_grid(scene):
    """Hash and decode the same snapshot, even if a producer replaces the file."""
    payload = (scene.work/'cloud.npz').read_bytes()
    survey = _checked(scene.root, sha256(payload).hexdigest())
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        data = dict(archive)
    totals = summary(data, len(scene.names))
    require(all(type(survey.get(k)) is int and survey[k] == v for k, v in totals.items())
            and data['good'].shape == scene.shape
            and scene.bounds == load(scene.work/'extent.json')['bounds']
            and np.array_equal(scene.o, scene.bounds[::2]),
            'measured grid summary changed')
    return data, fingerprint(survey)


def vote_source(root, survey):
    return dict(version=1, grid=survey, evidence=sha(root/'map/evidence.json'),
                votes=sha(root/'map/semantic_votes.npz'))


def verify(root, domain):
    record = _checked(root, sha(root/'geometry/cloud.npz'))
    expected = vote_source(root, fingerprint(record))
    require(fingerprint(domain.get('survey')) == fingerprint(expected), 'water survey binding changed')
    require(domain.get('grid') == sha(root/'map/grid.npz')
            and domain.get('plane') == sha(root/'map/plane.npz'), 'stale water map domain')


def check_map(scene):
    """Gate the map snapshot for the first, continuous and screened assemblies."""
    domain = load(scene.out/'domain.json')
    require(domain.get('views') == scene.names and domain.get('extent') == scene.bounds
            and domain.get('total') == scene.size, 'water map and survey disagree')
    require(load(scene.out/'evidence.json').get('binding') == sha(scene.root/'semantic.json'),
            'water vote source changed')
    verify(scene.root, domain)
