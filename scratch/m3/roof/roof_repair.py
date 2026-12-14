#!/usr/bin/env python3
"""Conservative audited second-pass roof candidate; never edits source vote."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,"/home/guo/data2/colmap_dense/m3_20261215/src/pipeline")
import mesh_io

def audit(vertices,faces,attrs,centers,ground=-108.1,radius=22.,min_height=8.):
    tri=vertices[faces]; fc=tri.mean(1); cr=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); area=np.linalg.norm(cr,axis=1)/2; nz=np.abs(cr[:,2]/np.maximum(np.linalg.norm(cr,axis=1),1e-12))
    original=attrs["label_id"].astype(np.uint8); audited=original.copy(); reason=np.zeros(len(faces),np.uint8)
    direct=attrs["direct_label_id"].astype(np.uint8); dviews=attrs["direct_class_view_count"].astype(np.uint16)
    for cx,cy,topz in centers:
        roi=np.hypot(fc[:,0]-cx,fc[:,1]-cy)<=radius
        roof=roi&(nz>.5)&(fc[:,2]>=ground+min_height)
        change=roof&(direct==1)&(dviews>=2)&(original!=1)
        audited[change]=1; reason[change]=1
    return fc,area,nz,original,audited,reason

def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",required=True);p.add_argument("--attrs",required=True);p.add_argument("--region",required=True);p.add_argument("--instances",required=True);p.add_argument("--out",required=True);p.add_argument("--radius",type=float,default=22.);p.add_argument("--min-height",type=float,default=8.);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True); ent=json.load(open(a.manifest))["meshes"]["A"]; reg=json.load(open(a.region)); m=mesh_io.load_mesh(ent["path"]);V=np.asarray(m["vertices"],float);F=np.asarray(m["faces"],int);M=np.asarray(ent["transform"]["matrix"],float);W=V@M[:3,:3].T+M[:3,3]; attrs=np.load(a.attrs); centers=[]
    for b in reg["L1"]["buildings"]:
        q=M@np.array([b["cx"],b["cy"],reg["ground"]+b["h"],1.]); centers.append(q[:3])
    fc,area,nz,orig,auditlab,reason=audit(W,F,attrs,centers,reg["ground"],a.radius,a.min_height);ids=np.load(a.instances)["building_instance_id"];rows=[]
    for i,(cx,cy,cz) in enumerate(centers,1):
        roi=np.hypot(fc[:,0]-cx,fc[:,1]-cy)<=a.radius;roof=roi&(nz>.5)&(fc[:,2]>=reg["ground"]+a.min_height)
        rows.append(dict(building=i,center_x=float(cx),center_y=float(cy),faces=int(roi.sum()),roof_faces=int(roof.sum()),roof_area_m2=float(area[roof].sum()),original_building=int(((orig==1)&roi).sum()),direct_building=int(((attrs["direct_label_id"]==1)&roi).sum()),eligible_direct_roof=int((roof&(attrs["direct_label_id"]==1)&(attrs["direct_class_view_count"]>=2)).sum()),audit_changes=int((reason==1).sum()),instance_ids=sorted(map(int,np.unique(ids[roi][ids[roi]>0])))))
    report={"method":"local ground height + roof geometry + direct building support; secondary labels separate","mesh_digest":ent["digest"],"parameters":{"radius_m":a.radius,"minimum_height_above_ground_m":a.min_height,"direct_class_views_min":2,"horizontal_abs_nz_min":0.5},"buildings":rows,"changes":int((reason==1).sum()),"input_invariants":{"faces":len(F),"label_counts":np.bincount(orig,minlength=8).tolist(),"evidence_counts":np.bincount(attrs["evidence_type"],minlength=3).tolist()},"limitations":"No building reclassification without direct building votes; no bridge/tree/road transfer. Local 5th-percentile ground refinement awaits per-class vote audit."}
    np.savez_compressed(out/"A_04_mesh_attributes_audited.npz",**{k:attrs[k] for k in attrs.files},audit_label_id=auditlab,audit_change_reason=reason);(out/"roof_audit.json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
