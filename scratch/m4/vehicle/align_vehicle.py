"""Build a non-destructive metric GLB overlay. Preview the orientation before placing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def axis(up):
    if up not in ("+x", "-x", "+y", "-y", "+z", "-z"):
        raise ValueError("specify the reviewed source up axis")
    z = np.eye(3)["xyz".index(up[1])] * (1 if up[0]=="+" else -1)
    x = np.eye(3)[np.argmin(np.abs(z))]
    return np.stack([x, np.cross(z, x), z])


def canonical(vertices, up):
    v = np.asarray(vertices, float)
    if v.ndim != 2 or v.shape[1]!=3 or len(v)<4 or not np.isfinite(v).all():
        raise ValueError("invalid source")
    first = axis(up)
    _, (w, h), angle = cv2.minAreaRect(np.ascontiguousarray(v@first[:2].T, np.float32))
    angle = np.deg2rad(angle + (90 if w<h else 0))
    c, s = np.cos(angle), np.sin(angle)
    basis = np.array([[c,s,0],[-s,c,0],[0,0,1]])@first
    coords = v@basis.T
    lo, hi = coords.min(0), coords.max(0)
    if np.any(hi-lo < 1e-7):
        raise ValueError("collapsed source")
    transform = np.eye(4)
    transform[:3,:3] = basis
    transform[:3,3] = -np.r_[(lo[:2]+hi[:2])/2,lo[2]]
    return transform, hi-lo


def placement(canon, extents, item):
    xy = np.array([np.cos(item["yaw"]),np.sin(item["yaw"])])
    slope = np.asarray(item["slope"], float)
    x = np.r_[xy, slope@xy]
    x /= np.linalg.norm(x)
    n = np.r_[-slope,1.]
    n /= np.linalg.norm(n)
    R = np.column_stack([x, np.cross(n,x), n])
    scale = item["length"]/extents[0]
    dims = extents*scale
    if not (3.65<=dims[0]<=5.65 and 1.4<=dims[1]<=2.55 and 1.05<=dims[2]<=2.3):
        raise ValueError("implausible car proportions")
    world = np.eye(4)
    world[:3,:3] = R*scale
    world[:3,3] = item["center"]
    matrix = world@canon
    if not np.isfinite(matrix).all() or np.linalg.det(matrix[:3,:3])<=0:
        raise ValueError("invalid placement")
    return matrix, dims, n


def preview(v, faces, path):
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (1020, 820), "#f5f6f8")
    draw = ImageDraw.Draw(image)
    for i, up in enumerate(("+x","-x","+y","-y","+z","-z")):
        t, dims = canonical(v, up)
        q = (v@t[:3,:3].T+t[:3,3])/dims.max()
        x,y = (i%2)*510,(i//2)*270
        draw.text((x+20,y+14),up+"  "+str(dims.round(3)),fill="black")
        uv = np.column_stack([x+250+420*q[:,0], y+252-210*q[:,2]])
        for tri in uv[faces]:
            draw.polygon(list(map(tuple,tri)),fill="#395672")
    image.save(path)


def main():
    import trimesh
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("shape", type=Path)
    p.add_argument("poses", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--up")
    args=p.parse_args()
    src = args.shape/"raw.glb"
    meta = json.loads((args.shape/"generation.json").read_text())
    if meta["sha256"] != sha(src) or meta["crop"]["gi"]%5 == 0:
        raise ValueError("invalid generated source binding")
    mesh=trimesh.load(str(src), force="mesh", process=False)
    if len(mesh.faces)!=meta["faces"] or not len(mesh.faces):
        raise ValueError("incomplete prototype")
    v=np.asarray(mesh.vertices)
    args.output.mkdir(parents=True, exist_ok=False)
    if not args.up:
        preview(v, np.asarray(mesh.faces), args.output/"orientation.png")
        return
    fit=json.loads(args.poses.read_text())
    if fit["frame"]!="terra_local_metric" or not fit["accepted"]:
        raise ValueError("invalid fit")
    canon, extents = canonical(v, args.up)
    scene=trimesh.Scene(base_frame="terra_local_metric")
    results={}
    for item in fit["accepted"]:
        key=item["instance"]
        if key in results or len(set(item["gi"]))<2 or any(gi%5==0 for gi in item["gi"]):
            raise ValueError("invalid instance or views")
        matrix, dims, normal = placement(canon, extents, item)
        placed = v@matrix[:3,:3].T+matrix[:3,3]
        gap = ((placed-np.asarray(item["center"]))@normal).min()
        if abs(gap) > 1e-5:
            raise ValueError("not on fitted plane")
        results[key]=dict(transform=matrix.tolist(), dimensions=dims.tolist(),
                          min_plane_gap_m=float(gap), pose=item)
        scene.add_geometry(mesh, node_name=key, geom_name=key, transform=matrix)
    file=args.output/"overlay.glb"
    scene.export(str(file))
    readback = trimesh.load(str(file), force="scene", process=False)
    if set(readback.graph.nodes_geometry)!=set(results):
        raise ValueError("overlay node mismatch")
    for key, result in results.items():
        mat, geom = readback.graph[key]
        if (not np.allclose(mat,result["transform"],atol=1e-6,rtol=0)
                or len(readback.geometry[geom].faces)!=len(mesh.faces)):
            raise ValueError("overlay readback")
    report=dict(status="experiment only; independent overlay, not RT or observed geometry",
                frame=fit["frame"], mesh_digest=fit["mesh_digest"], up=args.up,
                source=sha(src), fit=sha(args.poses), overlay=sha(file), instances=results)
    (args.output/"placement.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("verified overlay count",len(results))


if __name__=="__main__":
    main()
