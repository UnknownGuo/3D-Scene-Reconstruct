import csv,json
from pathlib import Path
from PIL import Image
import numpy as np

OUT=Path('/home/guo/data2/colmap_dense/m4_20261215/vehicle')
FRAMES=Path('/home/guo/data2/colmap_dense/m2/input/L1_frames_aug.csv')

def test_vehicle_artifacts_are_train_only_and_masks_pixel_aligned():
    rows=list(csv.DictReader(open(OUT/'view_quality.csv',newline='')))
    frame={int(r['global_index']):r for r in csv.DictReader(open(FRAMES,newline=''))}
    accepted=[r for r in rows if r['decision']=='accept']
    assert len(accepted)>0
    assert all(r['split']=='train' and frame[int(r['global_index'])]['split']=='train' for r in accepted)
    assert all(r['instance_id'] and r['source_face_ids'] and float(r['sam_box_iou'])>=.10 for r in accepted)
    for r in accepted:
        rgba=Image.open(OUT/r['rgba_file']).convert('RGBA')
        mask=Image.open(OUT/r['mask_file']).convert('L')
        assert rgba.size==mask.size==tuple(json.loads(r['crop_wh']))
        assert np.array_equal(np.asarray(rgba)[:,:,3],np.asarray(mask))
        assert np.asarray(mask).max()==255 and np.asarray(mask).sum()>0
        gray=Image.open(OUT/r['gray_file'])
        assert gray.mode=='L' and gray.size==rgba.size
        assert np.asarray(gray).ndim==2

def test_contact_sheet_and_summary_match_quality_rows():
    rows=list(csv.DictReader(open(OUT/'view_quality.csv',newline='')))
    contact=list(csv.DictReader(open(OUT/'instance_contact.csv',newline='')))
    summary=json.loads((OUT/'summary.json').read_text())
    n=sum(r['decision']=='accept' for r in rows)
    assert len(contact)==summary['instances']==115
    assert n==summary['crop_count']==summary['mask_count']==summary['grayscale_count']
    assert sum(int(r['accepted_views']) for r in contact)==n
