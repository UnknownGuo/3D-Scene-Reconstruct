import numpy as np


def test_centroid_depth_and_occlusion():
    # Isolate Open3D so a later lazy-import assertion remains meaningful.
    from multiprocessing import get_context
    job = get_context('spawn').Process(target=_test_centroid_depth_and_occlusion)
    job.start()
    job.join()
    assert job.exitcode == 0


def _test_centroid_depth_and_occlusion():
    from scratch.m3.qa import face_depth as fd
    from scratch.m3.refine.geometry import scene

    # Two sheets aligned with the principal ray. Do not vote for the back sheet.
    v = np.array([[-1,-1,z] if i == 0 else [1,-1,z] if i == 1 else [0,2,z]
                  for z in (10,20) for i in range(3)], dtype=float)
    f = np.arange(6).reshape(2,3)
    pose = np.eye(3), np.zeros(3), np.array([10,10,2,2]), np.array([4,4])
    normal = np.zeros((3,4,4)); normal[2] = 1
    points = v[f].mean(1)
    ray = scene(v, f)
    out = fd.zeros(len(f))
    for _ in range(3):
        fd.accumulate(out, ray, points, np.arange(2), pose, np.eye(4),
                      np.full((4,4),10.), normal)
    assert out['inside'].tolist() == [3,3]
    assert out['same'].tolist() == [3,0]
    assert out['occluded'].tolist() == [0,3]
    assert out['directions'].tolist() == [16,0]
    fd.accumulate(out, ray, points, np.arange(2), pose, np.eye(4),
                  np.full((4,4),20.), normal)
    assert out['farther_visible'].tolist() == [1,0]
    assert out['same'].tolist() == [3,0]
    normal[:] = 0
    fd.accumulate(out, ray, points, np.arange(2), pose, np.eye(4),
                  np.full((4,4),10.), normal)
    assert out['valid'].tolist() == [4,4]
    assert out['inside'].tolist() == [5,5]


def test_frustum_has_no_false_negatives():
    from scratch.m3.qa import face_depth as fd, view_support
    points = np.random.default_rng(117).uniform(-150, 150, (5300,3))
    mat = np.eye(4); mat[:3,3] = [100,2,25]
    pose = np.eye(3), np.ones(3), np.array([10,10,4,2]), np.array([8,4])
    blocks = fd.partition(points)
    ids = fd.candidates(blocks, mat, pose)
    expect = view_support.project(points, mat, pose)[1]
    assert len(np.unique(ids)) == len(ids) < len(points)
    assert set(np.flatnonzero(expect)) <= set(ids)


def test_unaligned_ply_header_does_not_break_raycast():
    # Isolate Open3D so a later lazy-import assertion remains meaningful.
    from multiprocessing import get_context
    job = get_context('spawn').Process(target=_test_unaligned_ply_header_does_not_break_raycast)
    job.start()
    job.join()
    assert job.exitcode == 0


def _test_unaligned_ply_header_does_not_break_raycast():
    from scratch.m3.qa import face_depth as fd
    v = np.ndarray((3,3), dtype='<f4', buffer=bytearray(37), offset=1)
    v[:] = np.eye(3)
    assert fd.ply_scene(v, np.array([[0,1,2]])) is not None

def test_oblique_ray_uses_range_not_optical_axis_depth():
    from scratch.m3.qa import face_depth as fd
    # At x/z=1, a 0.8 m optical-axis difference exceeds the 1 m range band.
    uv = np.array([[1.5, .5], [.5, .5]])
    n = np.zeros((3, 1, 2))
    n[2] = 1
    ix, delta = fd.ct.ranges(uv, np.full(2, 10.), np.ones(2, bool),
                             np.array([1., 1., .5, .5]), np.full((1, 2), 10.8), n)
    np.testing.assert_array_equal(ix, [0, 1])
    np.testing.assert_allclose(delta, [.8 * np.sqrt(2), .8])
    assert delta[0] > fd.BAND > delta[1]
