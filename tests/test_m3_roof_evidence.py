"""Roof conflicts require image evidence, elevated geometry and independent walls."""
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'pipeline'))
sys.path.insert(0, str(ROOT/'tests'))
from test_building_instances import MB
import building_instances as bi
import roof_evidence as re


def case():
    m = MB()
    f = np.asarray(m.box(0, 12, 0, 10, 0, 12))
    v = np.array(m.verts, np.float32)
    n = len(f)
    w = np.zeros((n,8), np.float32)
    w[:4,2], w[4:,1], w[2,1] = 6, 6, 2
    lab = w.argmax(1).astype(np.uint8)
    a = dict(label_id=lab.copy(), confidence=np.ones(n, np.float32), direct_label_id=lab.copy(),
             class_weight=w, all_class_view_count=w.astype(np.uint16),
             valid_view_count=np.full(n, 8, np.uint16),
             evidence_type=np.ones(n, np.uint8), smoothed=np.zeros(n, np.uint8),
             weight_best=w.max(1), class_view_count=w.max(1).astype(np.uint16),
             propagated_weight=np.zeros(n, np.float32))
    return v, f, a, bi.ClassTable(bi.load_vocab(bi.VOCAB_PATH)).cid, bi.CFG['m3']


def test_building_evidence_and_abstention():
    v, f, a, ids, cfg = case()
    src = {k:x.copy() for k,x in a.items()}
    out, rows = re.propose(v, f, a, ids, cfg)
    assert rows[0]['supported_m2'] == 60 and not rows[0]['reject']
    assert out['label_id'][:4].tolist() == [2,2,1,0]
    assert out['evidence_type'][:4].tolist() == [1,1,2,0]
    assert out['class_view_count'][:4].tolist() == [6,6,2,0]
    assert out['confidence'][2] == .25 and out['confidence'][3] == 0
    for k in a:
        np.testing.assert_array_equal(a[k],src[k])
        np.testing.assert_array_equal(out.get('source_'+k, out[k]), src[k])


@pytest.mark.parametrize('mode', ['canopy', 'no_wall', 'blind', 'one_view', 'low', 'wrong_counts'])
def test_reject_spurious_roofs(mode):
    v, f, a, ids, cfg = case()
    if mode == 'canopy':
        a['label_id'][3] = 3
    elif mode == 'no_wall':
        a['evidence_type'][4:] = 2
    elif mode == 'blind':
        a['label_id'][3] = a['evidence_type'][3] = 0
        a['valid_view_count'][3] = 0
        a['class_weight'][3] = a['all_class_view_count'][3] = 0
        a['direct_label_id'][3] = 0
    elif mode == 'one_view':
        a['all_class_view_count'][2,1] = 1
    elif mode == 'low':
        v[:,2] *= .5
    elif mode == 'wrong_counts':
        a['all_class_view_count'][2,1] = 9
        with pytest.raises(ValueError,match='class votes'):
            re.propose(v,f,a,ids,cfg)
        return
    out, rows = re.propose(v,f,a,ids,cfg)
    if mode == 'blind':
        assert out['label_id'][3] == out['evidence_type'][3] == 0
        assert not out['roof_inferred'][3]
    else:
        np.testing.assert_array_equal(out['label_id'],a['label_id'])
        assert not out['roof_inferred'].any()
        assert not rows or rows[0]['reject']


def test_bind_transform_and_class_order():
    table = bi.ClassTable(bi.load_vocab(bi.VOCAB_PATH))
    a = dict(vocab_sha256=np.array([table.digest]), classes=np.array(table.classes),
             vocab_version=np.array([table.version]), mesh_digest=np.array(['x']),
             face_order_sha1=np.array(['order']))
    manifest = dict(digest='x', units='m', up_axis='z', coordinate_frame='colmap',
                    transform={'type':'identity'})
    logged = dict(mesh=manifest.copy(), face_order_sha1='order')
    re.check_binding(a,logged,manifest,table)
    with pytest.raises(ValueError,match='transform'):
        re.check_binding(a,logged,dict(manifest,transform={'type':'other'}),table)
    with pytest.raises(ValueError,match='macro7'):
        re.check_binding(dict(a,classes=a['classes'][::-1]),logged,manifest,table)
