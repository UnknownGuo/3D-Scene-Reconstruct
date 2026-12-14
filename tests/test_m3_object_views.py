"""Geometric masks must respect the nearest surface and the frozen frame identity."""
from pathlib import Path
import sys
import csv
import subprocess
import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"pipeline"))
import building_instances as bi
from visible_masks import ViewFinder


def create(root, gi=11):
    v = np.array([[-1,-1,5],[1,-1,5],[1,1,5],[-1,1,5],
                  [-1,-1,8],[1,-1,8],[1,1,8],[-1,1,8]], np.float32)
    f = np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
    pose = dict(global_index=gi, C=[0,0,0], R_wc=np.eye(3).tolist(), split='train')
    poses = dict(frames={'x.jpg':pose}, wh=[320,240], K=[200,200,160,120], D=[0]*4)
    (root/'f').mkdir()
    assert cv2.imwrite(str(root/'f/x.jpg'),np.full((240,320,3),120,np.uint8))
    csvpath = root/'frames.csv'
    with csvpath.open('w',newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['global_index','flight','filename','relative_path','split','region'])
        w.writerow([gi,'f','x.jpg','f/x.jpg','train','A'])
    return ViewFinder(v,f,csvpath,poses,'A',root,bi.CFG["m3"]["object_views"])


def test_visible_mask_and_occluded_copy(tmp_path):
    # The Open3D runtime must stay isolated from the lazy-import contract.
    subprocess.run([sys.executable, __file__, str(tmp_path)], check=True)


def check_raycast(tmp_path):
    v = create(tmp_path)
    near, far = np.array([0,1]), np.array([2,3])
    assert not v.rank(far)
    assert not np.any(v.first_mask(far,v.cams[0][2]))
    row = v.package(near,tmp_path)
    stored = cv2.imread(str(tmp_path/'mask.png'),cv2.IMREAD_GRAYSCALE)
    assert stored.shape == (60,80) and row['mask_px'] == int(np.sum(stored>0)) == 400
    assert row['best_view_gi'] == 11
    assert stored[30,40] == 255 and stored[0,0] == 0
    assert v.package(far,tmp_path)['mask_type'] == 'no_supported_view'


@pytest.mark.parametrize('gi',[10,15])
def test_holdout_laundering_fails(tmp_path,gi):
    with pytest.raises(ValueError,match='training frame'):
        create(tmp_path,gi)


def test_no_grid_row_wrap():
    groups = bi._blob_grid(np.array([[0,1],[2,0]],float),np.ones(2,bool),1.)
    assert len(groups)==2
    groups = bi._blob_grid(np.array([[0,1],[0,0]],float),np.ones(2,bool),1.)
    assert len(groups)==1


if __name__ == "__main__":
    check_raycast(Path(sys.argv[1]))
