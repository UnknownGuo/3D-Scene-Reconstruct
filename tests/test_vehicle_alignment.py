import itertools

import numpy as np
import pytest

from scratch.m4.vehicle.align_vehicle import axis, canonical, placement
from scratch.m4.vehicle.fit_vehicles import Rejected, terrain, fit_group, intercept


@pytest.mark.parametrize("up", ["+x","-x","+y","-y","+z","-z"])
def test_source_origin_slope_scale_and_orientation(up):
    raw = np.array(list(itertools.product([1.,3.],[1.,1.8],[-1.,-.3])))
    raw = raw@axis(up)
    canonical_matrix, dims = canonical(raw, up)
    pose = dict(center=[24,80,-101], slope=[.04,-.03], yaw=.45, length=4.5)
    mat, size, normal = placement(canonical_matrix, dims, pose)
    assert np.allclose(size, [4.5,1.8,1.575])
    world = raw@mat[:3,:3].T+mat[:3,3]
    gap = (world-pose["center"])@normal
    assert np.allclose(np.sort(gap), [0]*4+[1.575]*4)
    assert np.allclose(world[gap<.001].mean(0), pose["center"])
    assert np.linalg.det(mat[:3,:3])>0


def test_terrain_requires_surrounding_support():
    xy = np.array([2.,3.])
    offsets = np.array(list(itertools.product([-5.,-3.,3.,5.],repeat=2)))
    points = np.column_stack([xy+offsets,7.0+offsets@[.01,.02]])
    assert np.allclose(terrain(points, xy), [.01,.02,7.])
    with pytest.raises(Rejected):
        terrain(points[:8], xy)
    assert np.allclose(intercept(np.r_[xy, 20],np.array([[0,0,-1]]),xy,
                                 terrain(points,xy),.75), [[2,3,7.75]])


def test_heading_wrap_and_baseline():
    a = np.array([0.,0.,4.4,2.1,.01])
    b = np.array([0.,0.,4.4,2.1,np.pi-.01])
    rows = [(1,a,[0,0,40]), (2,b,[20,0,40])]
    assert abs(fit_group(rows, np.zeros(2),np.array([0.,0.,1.]))["yaw"])<1e-7
    with pytest.raises(Rejected):
        fit_group(rows[:1], np.zeros(2),np.array([0.,0.,1.]))
    with pytest.raises(ValueError):
        placement(np.eye(4),np.ones(3),dict(center=[0,0,0],slope=[0,0],yaw=0,length=4.2))
