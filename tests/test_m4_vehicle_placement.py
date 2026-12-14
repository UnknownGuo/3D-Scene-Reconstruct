import csv, importlib.util, json
from pathlib import Path
import numpy as np

SCRIPT=Path(__file__).parents[1]/"scratch/m4/vehicle/place_prototypes.py"
spec=importlib.util.spec_from_file_location("place_prototypes",SCRIPT)
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def test_vehicle_prototype_transform_uses_metric_dims_and_floor(tmp_path):
    instances=tmp_path/"instances.csv"; prototypes=tmp_path/"prototypes.json"; out=tmp_path/"out.csv"
    instances.write_text("instance_id,kind,status,centroid_x,centroid_y,centroid_z,ground_z\n17,vehicle,accepted,1,2,4,3\n")
    prototypes.write_text(json.dumps({"schema":"m4.vehicle.prototypes.v1","prototypes":{"default":{
      "prototype_id":"carA","model_path":"carA.glb","dimensions_m":[4.2,1.8,1.5],"model_dimensions_m":[4.2,1.8,1.5],"yaw_rad":1.5707963267948966}}}))
    rows=mod.placement_rows(instances,prototypes,out)
    assert len(rows)==1 and rows[0]["units"]=="m"
    T=np.asarray(json.loads(rows[0]["transform_4x4"]))
    assert np.allclose(T[:3,3],[1,2,3])
    assert np.allclose(np.linalg.norm(T[:3,:3],axis=0)*[4.2,1.8,1.5],[4.2,1.8,1.5])
    assert rows[0]["placement_status"]=="generated_prototype"

def test_unknown_vehicle_gets_no_fabricated_prototype(tmp_path):
    instances=tmp_path/"instances.csv"; prototypes=tmp_path/"prototypes.json"; out=tmp_path/"out.csv"
    instances.write_text("instance_id,kind,status,centroid_x,centroid_y,centroid_z\n17,vehicle,accepted,1,2,4\n")
    prototypes.write_text(json.dumps({"schema":"m4.vehicle.prototypes.v1","prototypes":{}}))
    assert mod.placement_rows(instances,prototypes,out)==[]
