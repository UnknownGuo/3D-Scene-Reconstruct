import numpy as np
from scipy.spatial import cKDTree
from scratch.m4.vehicle.clearance import sat, nearby, plan_overlap, wheel_test


def test_triangle_not_just_centroid_or_aabb():
    tri = np.array(
        [
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            [[-9, 0, 0], [1, 0, 0], [0, 8, 0]],
            [[0.6, 0.6, 0.9], [0.8, 1.5, 2], [2, 1.5, 3]],
            [[0.4, 0.9, 0], [0.95, 0.7, 0], [1.0, 0.1, 0]],
            [[0.5, 0.5, 0.5], [0.5, 0.9, 0.5], [0.6, 0.6, 0.7]],
        ]
    )
    tri[3, 2, 1] = 0.25
    bounds = np.array([-0.5] * 3), np.array([0.5] * 3)
    assert sat(tri, *bounds).tolist() == [True, True, False, False, True]
    ids = nearby(tri.reshape(-1, 3), np.arange(15).reshape(5, 3), [bounds])[0]
    assert ids.tolist() == [0, 1, 3, 4]


def test_bad_pavement_is_not_replaced_by_floating_proxy():
    ring = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])
    tree = cKDTree(ring)
    plane = dict(z_at_origin=3.0, origin_xy=[0.0, 0.0], dz_dxy=[0.1, 0.2])
    z = 3.0 + ring @ plane["dz_dxy"]
    opt = dict(neighbours=3, maximum_wheel_distance_m=1.0, maximum_road_residual_m=0.2)
    pts = np.c_[ring, z]
    assert wheel_test(pts, plane, (tree, z), opt)["ok"]
    assert not wheel_test(pts, plane, (tree, z + 0.6), opt)["ok"]
    assert not wheel_test(pts + [4.0, 0.0, 0.0], plane, (tree, z), opt)["ok"]


def test_outline_retain_only_one_and_never_rescue_failed_row():
    def asset(j):
        return dict(
            outline=[[0, 0], [1, 0], [1, 1], [0, 1]],
            track=j,
            base=[0, 0, 2],
            height=2.0,
            fit_iou=1 - j * 0.01,
            reasons=[],
        )

    a, b, c = [asset(j) for j in range(1, 4)]
    a["reasons"].append("locked_observation")
    assert plan_overlap([a, c, b], dict(max_shared_area_m2=0.05)) == [b]
    assert c["reasons"] == ["asset_overlap"] and a["reasons"] == ["locked_observation"]
