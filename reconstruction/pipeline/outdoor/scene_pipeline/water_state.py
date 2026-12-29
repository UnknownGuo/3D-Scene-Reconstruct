"""Water handoff between the coarse assembly, optional write and reopened inspection."""

from hashlib import sha256
from io import BytesIO
import json

import numpy as np

from coreio import require, sha


def read_layer(path):
    """Hash the bytes we decode, including the actual JSON, not a second open."""
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    if path.suffix == '.json':
        return json.loads(payload), digest
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        require(len(data.files) == len(set(data.files)), 'duplicate water input')
        return dict(data), digest


def materials_signature(layers):
    """Bind the original direct roads and the evidence behind their placement."""
    digest = sha256()
    for key in sorted(layers):
        array = layers[key]
        digest.update(json.dumps([key, array.dtype.str, array.shape]).encode())
        digest.update(np.ascontiguousarray(array))
    return dict(version=1, materials=digest.hexdigest())


def original_roads(land, materials):
    return (land['src'] == 1) & (land['cls'] == 2) & (materials['reason'] == 1)


def terrain_result(out, height):
    """Bind the delivered surface and V5 source choice, excluding late vetoes."""
    choice = out/'vehicle_audit.json'
    receipt = dict(version=1, height=height)
    if choice.is_file():
        receipt['operators'] = sha(choice)
    if (out/'materials.json').is_file():
        land, digest = read_layer(out/'land.npz')
        require(height == digest, 'assembly terrain changed during verification')
        layers, _ = read_layer(out/'materials.npz')
        receipt['roads'] = materials_signature(dict(layers, direct=original_roads(land, layers)))
    return receipt


def revision_layers(parent, work):
    """Record each layer from the exact bytes consumed by the revision."""
    from .layers import read_layers

    inputs = dict(version=1)

    def observe(file):
        data, digest = read_layer(file)
        inputs[file.name] = digest
        return data

    layers = read_layers(parent, observe)
    for key in ('grid.npz', 'plane.npz'):
        require(inputs[key] == sha(work/key), 'changed revision input ' + key)
    if (parent/'materials.npz').is_file():
        materials = observe(parent/'materials.npz')
        check_parent(parent, layers[2], inputs['land.npz'], materials)
    return layers, inputs


def _revision_proof(record, before, out, protection):
    """A later rebuild of the parent cannot change the inputs used earlier."""
    revision = record.get('assembly')
    require(isinstance(revision, dict), 'assembly revision inputs missing')
    proof = revision.get('water_parent')
    materials, digest = read_layer(before/'materials.npz')
    expected = {'version': 1, 'materials.npz': digest}
    for key in ('grid.npz', 'plane.npz', 'land.npz'):
        expected[key] = sha(before/key)
    require(isinstance(proof, dict) and type(proof.get('version')) is int
            and proof == expected, 'assembly revision inputs changed')
    for key in ('grid.npz', 'plane.npz'):
        require(sha(out/key) == expected[key], 'assembly revision layer changed')
    if protection is not None:
        direct = materials['direct']
        require(direct.dtype == bool and direct.shape == protection.shape,
                'assembly protection layout')
        protection |= direct
    return expected['land.npz']


def road_limits(root, height, direct):
    """Keep ancestor road vetoes without adding them to the measured materials."""
    if not (root/'structure.json').is_file():
        return direct
    protected = direct.copy()
    terrain_source(root, height, protection=protected)
    return protected


def terrain_source(root, height, *, protection=None):
    """Follow documented structure passes back to the measured assembly.

    An unchanged pass shares a directory. A changed pass records the
    output ground, demotions, and original model. Both preserve the
    original vote domain. Never infer lineage from equal dimensions.
    """
    trail = {}
    while (root/'structure.json').is_file():
        require(root.name not in trail, 'cyclic assembly lineage')
        record, digest = read_layer(root/'structure.json')
        require(isinstance(record, dict), 'assembly revision record')
        name = record.get('parent')
        require(type(name) is str and name not in ('', '.', '..')
                and '/' not in name and root.resolve() == root, 'assembly parent name')
        parent = root.parent/name
        out, before = root/'assembly', parent/'assembly'
        link = root/'map'
        require(parent.resolve() == parent and parent != root
                and link.is_symlink() and root/link.readlink() == parent/'map'
                and record.get('old_scene') == sha(before/'Scene.blend')
                and sha(out/'domain.json') == sha(before/'domain.json'), 'assembly input changed')
        prior = None
        if record.get('applied') is True:
            require(not out.is_symlink() and height == record.get('ground')
                    and sha(out/'section_evidence.npz') == record.get('demotion_map'),
                    'assembly surface revision changed')
            # A layer-only diagnostic can predate a completed assembly.
            # Every published revision and every W2 decision needs the proof.
            if protection is not None or 'assembly' in record or (out/'coarse.json').is_file():
                prior = _revision_proof(record, before, out, protection)
        else:
            require(record.get('applied') is False and out.is_symlink()
                    and root/out.readlink() == before, 'assembly shared output changed')
        trail[root.name] = digest
        height = prior or sha(before/'land.npz')
        root = parent
    return terrain_result(root/'assembly', height), trail


def check_parent(out, land, height, materials):
    # A minimal projection preview can predate the first solid assembly.
    # A complete coarse scene always has a height and a material record.
    path = out/'coarse.json'
    complete = (out/'pre_mesh.json').is_file() or (out/'materials.json').is_file()
    if not path.is_file():
        require(not complete, 'missing coarse assembly')
        return materials['direct']
    coarse, _ = read_layer(path)
    complete |= bool({'whole', 'visible', 'water_inputs'} & coarse.keys())
    if complete or 'height' in coarse:
        require(height == coarse.get('height'), 'coarse height changed')
    require(sha(out/'inventory.json') == coarse.get('inventory')
            and sha(out/'solids.npz') == coarse.get('mesh_sha'), 'coarse objects changed')
    if complete:
        # The post-assembly protection can grow. It may not remove the
        # original direct road, or substitute a different material layer.
        original = original_roads(land, materials)
        proof = coarse.get('water_inputs')
        require(isinstance(proof, dict) and type(proof.get('version')) is int
                and proof == materials_signature(dict(materials, direct=original)),
                'coarse material observations changed')
        direct = materials['direct']
        require(direct.dtype == bool and direct.shape == original.shape
                and not (original & ~direct).any(), 'lost direct road protection')
        return original
    return materials['direct']


QUALITY = ('wheel_gt20cm', 'missing_contacts', 'tree_gt40cm', 'unresolved_water', 'no_nearby_anchor')
REPORTS = ('assembly/qa.json', 'diagnostics/health.json')


def quality(root, model, land):
    """Bind the two sides of the non-regression test to their own exports."""
    (qa, renderer), (health, analysis) = (read_layer(root/key) for key in REPORTS)
    require(qa['sha'] == model and qa['errors'] == [] and health['sha'] == model,
            'quality reports for different export')
    require(all(type(health[k]) is int and health[k] >= 0 for k in QUALITY),
            'invalid quality counter')
    require(health['tree_gt40cm'] == qa['tree_base_open_or_gt40']
            and health['missing_contacts'] == qa['missing']
            and health['wheel_gt20cm'] == sum(abs(v) > .2 for row in qa['contact'].values()
                                               for v in row if v is not None), 'quality contacts')
    # Older summaries lack the detailed object and land counts. The
    # standard export includes all three and can be checked against them.
    if 'objects' in qa or 'water' in health or 'building_records' in health:
        require(health.get('water') == int((land['w'] > 0).sum())
                and health['unresolved_water'] == int(land['ambig'].sum()), 'quality water count')
        records = health.get('building_records')
        require(isinstance(records, list)
                and all(type(r.get('edge_cells')) is int and r['edge_cells'] >= 0 for r in records)
                and health['no_nearby_anchor'] == sum(r['edge_cells'] == 0 for r in records),
                'quality building anchors')
    return qa, health, dict(zip(REPORTS, (renderer, analysis)))


def buildings(out, blocked):
    """Use the same polygon union and pixel convention as both building writers."""
    import shapely as sh
    from builders import objects
    from scene_pipeline.buildings.inventory import footprint

    require(blocked.dtype == bool and blocked.ndim == 2, 'invalid building protection')
    records, digest = read_layer(out/'inventory.json')
    if (out/'coarse.json').is_file():
        require(read_layer(out/'coarse.json')[0]['inventory'] == digest, 'coarse inventory changed')
    group = [r for r in records if r['cls'] == 'building']
    if group:
        poly = footprint(group)
        expected = objects.raster(poly, blocked.shape)
        require(not (expected & ~blocked).any(), 'lost building protection')
        # Integer boundary rounding can omit a centre inside an
        # oblique wall. Add that exact test to the local veto only.
        y, x = np.ogrid[:blocked.shape[0], :blocked.shape[1]]
        blocked |= sh.intersects_xy(poly, .5*(x+.5), .5*(y+.5))
    return records
