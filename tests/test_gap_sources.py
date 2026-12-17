import numpy as np
import pytest


def test_holes_do_not_borrow_last_face_or_claim_measurements():
    from scratch.m3.qa.gap_sources import classify
    mask = np.array([[True]*7+[False]])
    top = np.array([[-1,-1,-1,-1,-1,0,1,-1]])
    dep = np.array([[0,0,0,0,3,0,1,0]])
    sight = dict(index=np.array([0,1,2,3,5]), inside=[0,3,3,3,5], in_range=[0,2,3,3,5],
                 available=[0,0,3,3,5], nearer=[0,0,3,1,5])
    q = classify(mask,top,dep,sight,3)
    assert q.tolist()==[[1,2,4,5,6,0,0,0]]
    with pytest.raises(ValueError):
        classify(mask,top,dep,dict(sight,index=np.array([0,1,3,4])),3)


def test_candidates_only_reuse_real_cloud_samples():
    from scratch.m3.qa.gap_sources import extract
    from scratch.m3.refine.cloud import POINT
    cloud = np.zeros(3, dtype=POINT)
    cloud['x'] = [0.2, 1.2, 1.7]
    mat = np.eye(4); mat[2,3] = 5
    keep = np.array([[False,True]])
    g = dict(x0=0, y0=0, step=1, nx=2, ny=1)
    ix, xyz, where = extract(cloud, mat, g, keep)
    assert ix.tolist() == [1,2] and where.tolist() == [1,1]
    assert np.allclose(xyz, [[1.2,0,5],[1.7,0,5]])


def test_depth_behind_front_sheet_is_not_new_surface_support():
    from scratch.m3.qa.gap_sources import support
    delta = np.array([.1, .1, 2., -2.])
    hit = np.array([np.inf, -5., 3., 0.])
    agree, through, hidden = support(delta, hit, .5)
    assert agree.tolist() == [True,False,False,False]
    assert through.tolist() == [False,False,True,False]
    assert hidden.tolist() == [False,True,False,False]


@pytest.mark.parametrize('case', ['duplicate', 'overflow'])
def test_verify_samples_rejects_invalid_frames_even_without_points(tmp_path, monkeypatch, case):
    from scratch.m3.qa import gap_sources as gs
    names = ['a', 'b', 'a'] if case == 'duplicate' else [str(i) for i in range(65536)]
    monkeypatch.setattr(gs.fd.ct.dc, 'frozen', lambda *args: (names, {}, None, {}))
    with pytest.raises(ValueError, match='frame'):
        gs.verify_samples(tmp_path, None, None, np.empty((0, 3)), .5)


def test_verify_samples_accepts_uint16_limit(tmp_path, monkeypatch):
    from scratch.m3.qa import gap_sources as gs
    names = [str(i) for i in range(65535)]
    monkeypatch.setattr(gs.fd.ct.dc, 'frozen', lambda *args: (names, {}, None, {}))
    result = gs.verify_samples(tmp_path, None, None, np.empty((0, 3)), .5)
    assert set(result) == {'agree', 'through', 'hidden', 'valid'}
    assert all(x.dtype == np.uint16 and x.shape == (0,) for x in result.values())
