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


def check_parent(out, land, height, materials):
    # A minimal projection preview can predate the first solid assembly.
    # A complete coarse scene always has a height and a material record.
    path = out/'coarse.json'
    complete = (out/'pre_mesh.json').is_file() or (out/'materials.json').is_file()
    if not path.is_file():
        require(not complete, 'missing coarse assembly')
        return
    coarse, _ = read_layer(path)
    complete |= bool({'whole', 'visible', 'water_inputs'} & coarse.keys())
    if complete or 'height' in coarse:
        require(height == coarse.get('height'), 'coarse height changed')
    require(sha(out/'inventory.json') == coarse.get('inventory')
            and sha(out/'solids.npz') == coarse.get('mesh_sha'), 'coarse objects changed')
    if complete:
        # The post-assembly protection can grow. It may not remove the
        # original direct road, or substitute a different material layer.
        original = (land['src'] == 1) & (land['cls'] == 2) & (materials['reason'] == 1)
        proof = coarse.get('water_inputs')
        require(isinstance(proof, dict) and type(proof.get('version')) is int
                and proof == materials_signature(dict(materials, direct=original)),
                'coarse material observations changed')
        direct = materials['direct']
        require(direct.dtype == bool and direct.shape == original.shape
                and not (original & ~direct).any(), 'lost direct road protection')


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
