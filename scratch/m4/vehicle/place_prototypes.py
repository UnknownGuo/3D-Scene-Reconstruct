#!/usr/bin/env python3
"""M4 vehicle prototype batch placement manifest utilities."""
import argparse, csv, json
from pathlib import Path
import numpy as np

def placement_rows(instances_csv, prototypes_json, output_csv):
    specs=json.loads(Path(prototypes_json).read_text())
    if specs.get("schema") != "m4.vehicle.prototypes.v1":
        raise ValueError("expected m4.vehicle.prototypes.v1")
    prototypes=specs.get("prototypes", {})
    rows=list(csv.DictReader(Path(instances_csv).open(newline="")))
    out=[]
    for r in rows:
        if r.get("kind") != "vehicle" or r.get("status") != "accepted": continue
        iid=str(r["instance_id"])
        proto=prototypes.get(iid) or prototypes.get("default")
        if not proto: continue
        dims=np.asarray(proto["dimensions_m"],dtype=float)
        if dims.shape!=(3,) or not np.all(np.isfinite(dims)) or np.any(dims<=0):
            raise ValueError("prototype dimensions_m must be positive [length,width,height]")
        source_dims=np.asarray(proto.get("model_dimensions_m", []),dtype=float)
        if source_dims.shape!=(3,) or not np.all(np.isfinite(source_dims)) or np.any(source_dims<=0):
            raise ValueError("model_dimensions_m is required: measured source mesh bounds in meters")
        center=np.array([float(r[k]) for k in ("centroid_x","centroid_y","centroid_z")])
        yaw=float(proto.get("yaw_rad",0.0))
        c,s=np.cos(yaw),np.sin(yaw)
        R=[[c,-s,0],[s,c,0],[0,0,1]]
        base_z=float(r.get("ground_z", center[2]-dims[2]/2))
        T=np.eye(4); T[:3,:3]=np.asarray(R) @ np.diag(dims/source_dims); T[:3,3]=[center[0],center[1],base_z]
        out.append(dict(instance_id=iid,prototype_id=proto["prototype_id"],source_model=proto["model_path"],
             units="m",coordinate_frame="terra_local_metric",dimensions_m=json.dumps(dims.tolist()),model_dimensions_m=json.dumps(source_dims.tolist()),
             yaw_rad=yaw,ground_z_m=base_z,transform_4x4=json.dumps(T.tolist()),
             placement_status="generated_prototype" if proto.get("model_path") else "conservative_proxy_required"))
    cols=["instance_id","prototype_id","source_model","units","coordinate_frame","dimensions_m","model_dimensions_m","yaw_rad","ground_z_m","transform_4x4","placement_status"]
    with Path(output_csv).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(out)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instances-csv",required=True); p.add_argument("--prototypes-json",required=True); p.add_argument("--output-csv",required=True)
    a=p.parse_args(); print(json.dumps({"placed":len(placement_rows(a.instances_csv,a.prototypes_json,a.output_csv))}))
