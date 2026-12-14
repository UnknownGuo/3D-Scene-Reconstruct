import importlib.util
from pathlib import Path
import numpy as np
from PIL import Image

SCRIPT=Path(__file__).parents[1]/"scratch/m4/vehicle/dinov3_gray_clusters.py"
spec=importlib.util.spec_from_file_location("dinov3_gray_clusters",SCRIPT)
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def row(instance,quality,bbox="0,0,10,10",gi=4,sam=2):
    return {"instance_id":instance,"global_index":str(gi),"sam_box_index":str(sam),
            "projected_bbox":f"[{bbox}]","bbox_iou":"0.5","sam_box_iou":"0.5",
            "visible_ratio":"1","mask_confidence_mean":"0.9","component_area_px":"10000",
            "quality_score":str(quality)}

def test_shared_camera_sam_box_overlapping_face_fragments_dedupe_deterministically():
    a=row("A_v1",.4); b=row("A_v2",.8)
    kept,dups=mod.deduplicate([a,b])
    assert [x["instance_id"] for x in kept]==["A_v2"]
    assert dups[0]["duplicate_of"]=="A_v2"
    c=row("A_v3",.9,bbox="30,30,40,40")
    kept,_=mod.deduplicate([a,c])
    assert {x["instance_id"] for x in kept}=={"A_v1","A_v3"}

def test_axis_normalization_uses_midgray_masked_background_and_180_pair():
    g=np.full((50,100),180,np.uint8); m=np.zeros((50,100),np.uint8); m[20:30,10:90]=255
    views,angle=mod.canonical_views(Image.fromarray(g),Image.fromarray(m),64)
    assert len(views)==2 and all(im.size==(64,64) for im in views)
    arr=np.asarray(views[0])
    assert arr[0,0]==127 and np.any(arr>127)
    assert np.isfinite(angle)

def test_k_selection_is_repeatable():
    rng=np.random.default_rng(7)
    X=np.concatenate([rng.normal(-3,.1,(8,4)),rng.normal(3,.1,(8,4))])
    a=mod.choose_k(X,2,4); b=mod.choose_k(X,2,4)
    assert a[0]==b[0]==2
    assert np.array_equal(a[1],b[1])
