#!/usr/bin/env python3
"""Generate explicit face-exclusion candidates and topology audit; never edits sources."""
import json, os, sys
import numpy as np
REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO,"pipeline"))
import mesh_io
BASE="/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis"
OUT=os.environ.get("R5_REPAIR_OUT",os.path.join(REPO,"runs/r5/repair"))

def read(path):
    with open(path,"rb") as f:
        fmt, elems=mesh_io._header(f)
        if fmt=="ascii": return mesh_io._read_ascii(f,elems)
        return mesh_io._read_binary(f,elems,"<" if fmt=="binary_little_endian" else ">")

def edge_counts(F,nv):
    e=np.concatenate((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]),axis=0)
    e.sort(axis=1)
    ids=e[:,0].astype(np.int64)*np.int64(nv)+e[:,1]
    u,c=np.unique(ids,return_counts=True)
    pairs=np.column_stack((u//nv,u%nv))
    return pairs,c

def components(V,F):
    import open3d as o3d
    if F.size == 0:
        return {"count": 0, "largest_faces": 0, "components_under_100_faces": 0,
                "coordinate_note": "topology only; no faces"}
    # Use only labels and triangle counts. Component area is undefined for a NaN input.
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32)))
    labels,counts,areas=m.cluster_connected_triangles()
    counts=np.asarray(counts)
    return {"count":int(len(counts)),"largest_faces":int(counts.max()) if len(counts) else 0,
            "components_under_100_faces":int(np.sum(counts<100)),
            "coordinate_note":"face-connectivity components; original coordinates, component areas ignored"}

def stats(V,F):
    e,c=edge_counts(F,len(V)); b=e[c==1]; nm=e[c>2]
    # Boundary connected components are an estimate of boundary rings; degree defects are reported.
    if len(b):
        unique,deg=np.unique(b.ravel(),return_counts=True)
        # boundary graph component count via compact adjacency DFS
        adj={int(v):[] for v in unique}
        for a,z in b: adj[int(a)].append(int(z)); adj[int(z)].append(int(a))
        seen=set(); rings=0
        for v in adj:
            if v not in seen:
                rings+=1; stack=[v]; seen.add(v)
                while stack:
                    for w in adj[stack.pop()]:
                        if w not in seen: seen.add(w); stack.append(w)
    else: deg=np.array([]); rings=0
    return {"components":components(V,F),"boundary_edges":int(len(b)),"boundary_ring_components_estimate":int(rings),
            "boundary_degree_not_2_vertices":int(np.sum(deg!=2)),"nonmanifold_edges":int(len(nm))}

def write_ply(path,V,F):
    with open(path,"wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty double x\nproperty double y\nproperty double z\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n"%(len(V),len(F))).encode())
        np.asarray(V,dtype="<f8").tofile(f)
        for tri in F: f.write(bytes([3])); f.write(np.asarray(tri,dtype="<i4").tobytes())

def build_candidate(V, F):
    if F.ndim != 2 or F.shape[1] != 3:
        raise ValueError("faces must have shape (n, 3)")
    if len(F) == 0:
        raise ValueError("candidate requires at least one face")
    if F.min() < 0 or F.max() >= len(V):
        raise ValueError("face index out of range")
    bad_vertices = np.flatnonzero(~np.isfinite(V).all(axis=1))
    bad_faces = np.flatnonzero(np.isin(F, bad_vertices).any(axis=1))
    cross = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    degenerate_faces = np.flatnonzero(areas <= 1e-12)
    excluded_faces = np.union1d(bad_faces, degenerate_faces)
    keep = np.ones(len(F), dtype=bool)
    keep[excluded_faces] = False
    source_faces = np.flatnonzero(keep)
    if not len(source_faces):
        raise ValueError("no usable face remains")
    kept_faces = F[keep]
    source_vertices = np.unique(kept_faces)
    old_to_new = np.full(len(V), -1, dtype=np.int64)
    old_to_new[source_vertices] = np.arange(len(source_vertices))
    return bad_vertices, excluded_faces, degenerate_faces, source_faces, source_vertices, old_to_new[kept_faces]

def main():
    os.makedirs(OUT,exist_ok=False); report={}
    items=[("roof15",BASE+"/roof15_2048/meshed-roof15.ply","nan"),
           ("roofsouth25",BASE+"/roofsouth25_2048/meshed-roofsouth25.ply","nan"),
           ("target_fullA_roi",BASE+"/target_fullA_roi_poisson.ply","degenerate")]
    for key,src,mode in items:
        V,F,fc,vc=read(src)
        badv, exclude, deg, source_faces, used, Fn = build_candidate(V, F)
        Vk = V[used]
        before=stats(V,F); after=stats(Vk,Fn)
        out=os.path.join(OUT,key+"_face_exclusion_candidate.ply"); write_ply(out,Vk,Fn); mesh_io.load_mesh(out)
        np.savez_compressed(os.path.join(OUT,key+"_mapping.npz"),candidate_face_to_source=source_faces,candidate_vertex_to_source=used,excluded_source_faces=exclude,bad_source_vertices=badv)
        report[key]={"source":src,"bad_vertices":badv.tolist(),"excluded_source_faces":exclude.tolist(),"excluded_degenerate_faces":deg.tolist(),"faces_before":len(F),"faces_after":len(Fn),"vertices_before":len(V),"vertices_after":len(Vk),"before":before,"after":after,"formal_load_mesh_candidate":"PASS","hole_area":"unknown: no closed boundary-loop area estimate implemented; do not infer fill area","risk":"Face exclusion opens boundaries and may remove valid surface; boundary graph components are ring estimates only; no reconstruction, attributes, or fill; candidate is not a repaired/accepted mesh."}
    with open(os.path.join(OUT,"summary.json"),"w") as f: json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
