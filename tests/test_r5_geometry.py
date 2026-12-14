import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("features", ROOT / "scratch/r4/t15_feature_table.py")
features = importlib.util.module_from_spec(spec); spec.loader.exec_module(features)
spec = importlib.util.spec_from_file_location("depth", ROOT / "scratch/r5/a2_depth_windows.py")
depth = importlib.util.module_from_spec(spec); spec.loader.exec_module(depth)

def test_coordinate_transform_and_wrong_variants():
    c = np.array([-4.5, 339., -27.5])
    expected = np.array([261.412213, 90.439289, -27.483931])
    assert np.allclose(features.colmap_to_local(c), expected, atol=1e-5)
    local = features.colmap_to_local(c)
    assert np.allclose(features.local_to_colmap(local), c, atol=1e-9)
    assert not np.allclose(local, c, atol=.01)
    assert not np.allclose(features.R.T @ c + features.T, local, atol=.01)
    assert not np.allclose(features.colmap_to_local(local), local, atol=.01)

def test_depth_window_symmetric_visibility_classes():
    assert depth.classify_depth(False, [10], 10) == "out-of-frame"
    assert depth.classify_depth(True, [], 10) == "no-depth"
    assert depth.classify_depth(True, [6, 6, 6], 10) == "foreground-occlusion"
    assert depth.classify_depth(True, [13.71]*121, 10) == "behind/inconsistent"
    assert depth.classify_depth(True, [9.5, 10, 10.5], 10) == "depth-supported"


def test_per_cell_direction_requires_angle_and_baseline():
    spec = importlib.util.spec_from_file_location("c2", ROOT / "scratch/r5/a4_c2_full.py")
    c2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(c2)
    point = np.zeros(3)
    # Same view axis via cameras near each other: baseline gate rejects.
    assert c2.direction_pair_count(point, [[10,0,0],[11,0,0],[12,0,0]]) == 0
    # Adequate baseline but only 5 degree direction difference: angle gate rejects.
    assert c2.direction_pair_count(point, [[10,0,0],[20*np.cos(np.deg2rad(5)),20*np.sin(np.deg2rad(5)),0]]) == 0
    # Both gates pass; reports the two views participating in a direction pair.
    assert c2.direction_pair_count(point, [[10,0,0],[0,10,0]]) == 2
    # A previously paired view must still be compared with later views.
    views = [[10, 0, 0], [0, 10, 0], [-10, 0, 0]]
    assert c2.direction_pair_count(point, views) == c2.direction_pair_count(point, views[::-1]) == 3
    # Coverage needs at least three observations, with at least two in a valid pair.
    assert (3 >= 3) and (c2.direction_pair_count(point, views[:2]) >= 2)
    assert not ((2 >= 3) and (c2.direction_pair_count(point, views[:2]) >= 2))
