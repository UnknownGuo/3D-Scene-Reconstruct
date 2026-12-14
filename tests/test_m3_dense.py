"""External tool inputs and COLMAP channel-planar map format."""
from pathlib import Path
import csv
import json
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'pipeline'))
from scratch.m3.train_workspace import check_queue, digest
from scratch.m3.dense import inspect_pair, inventory


def fixture(tmp_path, name='p.jpg'):
    for folder,c,arr in (
            ('depth_maps',1,[0,1,2,3]),
            ('normal_maps',3,[0,1,0,0, 0,0,1,0, 0,0,0,1])):
        path=tmp_path/'stereo'/folder/(name+'.geometric.bin')
        path.parent.mkdir(parents=True)
        path.write_bytes(f'2&2&{c}&'.encode()+np.asarray(arr,'<f4').tobytes())
    return path


def test_planar_pair_inventory(tmp_path):
    p = fixture(tmp_path)
    row = inspect_pair(tmp_path,'p.jpg')
    assert row['positive_pixels']==3 and row['paired_pixels']==3
    assert row['normal_fraction']==.75 and row['paired_given_positive']==1.
    inventory(tmp_path,['p.jpg'])
    assert json.loads((tmp_path/'inventory.json').read_text())['empty']==[]
    with pytest.raises(ValueError,match='missing or unexpected'):
        inventory(tmp_path,['p.jpg','q.jpg'])
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError,match='truncated'):
        inspect_pair(tmp_path,'p.jpg')


def test_nonfinite_rejected(tmp_path):
    p = fixture(tmp_path)
    p.write_bytes(p.read_bytes()[:-4]+np.array([np.nan],'<f4').tobytes())
    with pytest.raises(ValueError,match='nonfinite'):
        inspect_pair(tmp_path,'p.jpg')


def table(root, gi=21):
    p=root/'A.csv'
    with p.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['global_index','region','filename','split'])
        w.writerow([gi,'A','one.jpg','train'])
    (root/'A.txt').write_text('one.jpg\n')
    (root/'selection.json').write_text(json.dumps(dict(tables=dict(A=dict(rows=1,sha256=digest(p))))))
    return p


def test_queue_digest_edit_and_identity(tmp_path):
    p=table(tmp_path)
    assert check_queue(tmp_path,'A')==['one.jpg']
    p.write_text(p.read_text()+'x')
    with pytest.raises(ValueError,match='digest'):
        check_queue(tmp_path,'A')
    for gi in [20,25]:
        table(tmp_path,gi)
        with pytest.raises(ValueError,match='train selection'):
            check_queue(tmp_path,'A')
    table(tmp_path)
    (tmp_path/'A.txt').write_text('two.jpg\n')
    with pytest.raises(ValueError,match='train selection'):
        check_queue(tmp_path,'A')
