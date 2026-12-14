import json
import sys

import numpy as np

sys.path.insert(0, "/home/guo/data2/colmap_dense/m3_20261215/src/pipeline")
import mesh_io  # noqa: E402

man = json.load(open("/home/guo/data2/colmap_dense/m2/input/L1_mesh_manifest.json"))["meshes"]["A"]
mesh = mesh_io.load_mesh(man["path"])
V = np.asarray(mesh["vertices"], np.float64)
F = np.asarray(mesh["faces"], np.int64)
M = np.asarray(man["transform"]["matrix"])
V = V @ M[:3, :3].T + M[:3, 3]

import open3d as o3d  # noqa: E402

scene = o3d.t.geometry.RaycastingScene()
scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
out = {}
for band, x, y, z in (("1.35", 233.2, -53.0, -108.962), ("3.2", 239.7, -30.1, -108.104),
                      ("4.9", 232.7, -48.8, -108.801)):
    rays = o3d.core.Tensor([[x, y, -200.0, 0.0, 0.0, 1.0]], dtype=o3d.core.Dtype.Float32)
    hit = scene.cast_rays(rays)
    t = float(hit["t_hit"].numpy()[0])
    surf = -200.0 + t if np.isfinite(t) else None
    clearance = z - surf if surf is not None else None
    # 判定：埋入 (clearance < 0.5 m) 则抬到地表上 1.5 m；否则用原测量 z
    used = round(surf + 1.5, 3) if clearance is not None and clearance < 0.5 else z
    out[band] = dict(rx_xy=[x, y], rx_z_survey=z, surface_z=round(surf, 3) if surf is not None else None,
                     clearance_m=round(clearance, 3) if clearance is not None else None,
                     rx_z_used=used, lifted=bool(clearance is not None and clearance < 0.5))
    print(band, out[band])
json.dump(out, open("/home/guo/data2/colmap_dense/m3_20261215/rf/rx_surface_check.json", "w"), indent=1)
print("written rf/rx_surface_check.json")
