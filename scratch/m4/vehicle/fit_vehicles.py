"""Fit a separate vehicle overlay from train-only masks and nearby pavement."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


class Rejected(ValueError):
    """Only geometric exclusions may be counted as candidate rejections."""


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def terrain(neighbors, xy):
    """Robust local plane. Require actual support on several sides of the vehicle."""
    delta = neighbors[:, :2]-xy
    r = np.linalg.norm(delta, axis=1)
    keep = (r >= 3) & (r <= 9)
    A = np.column_stack([delta, np.ones(len(r))])
    z = neighbors[:, 2]
    for _ in range(3):
        if keep.sum() < 9:
            raise Rejected("little pavement")
        vector = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        keep &= np.abs(A@vector-z) < .3
    if (keep.sum() < 9 or np.linalg.norm(vector[:2]) > .12
            or cv2.pointPolygonTest(cv2.convexHull(delta[keep].astype('f')), (0, 0), False) < 0):
        raise Rejected("unreliable pavement")
    return vector


def intercept(source, ray, xy, plane, height):
    n = np.r_[-plane[:2], 1.]
    d = ray@n
    if np.any(d >= -.5):
        raise Rejected("grazing")
    t = ((np.r_[xy, plane[2]+height]-source)@n)/d
    if np.any(t <= 0):
        raise Rejected("negative ray")
    return source + ray*t[:, None]


def rectangle(points):
    center, (length, width), angle = cv2.minAreaRect(np.asarray(points[:, :2], np.float32))
    if width > length:
        length, width, angle = width, length, angle+90.
    return np.array([*center, length, width, np.deg2rad(angle % 180)])


def fit_view(r, mask_root, model, matrix, xy, plane):
    gi = int(r['global_index'])
    file = r['instance_id']+'_gi'+str(gi)+'_mask.png'
    if r['mask_file'] != file:
        raise RuntimeError("mask identity")
    mask = cv2.imread(str(mask_root/file), cv2.IMREAD_GRAYSCALE)
    x, y, x2, y2 = json.loads(r['crop_xyxy_source'])
    if mask is None or mask.shape != (y2-y, x2-x):
        raise RuntimeError("mask shape")
    yy, xx = np.nonzero(mask)
    if len(xx) < 400 or xx.min()==0 or yy.min()==0 or xx.max()==x2-x-1 or yy.max()==y2-y-1:
        raise Rejected("cut mask")
    uv = cv2.convexHull(np.column_stack([xx+x, yy+y]).astype("f"))[:, 0]
    name = Path(r['filename']).name
    C = model.pose(name)[2]
    rays = (model.unproject(name, uv, np.ones(len(uv)))-C) @ matrix[:3, :3].T
    source = C@matrix[:3, :3].T+matrix[:3, 3]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    rect = rectangle(intercept(source, rays, xy, plane, .75))
    if not (3.2 <= rect[2] <= 6.2 and 1.35 <= rect[3] <= 3.4 and rect[2]/rect[3] > 1.42
            and np.linalg.norm(rect[:2]-xy) < 2.5):
        raise Rejected("extent")
    return rect, source


def fit_group(views, xy, plane):
    if len(views) < 2:
        raise Rejected("insufficient views")
    boxes, cameras = np.array([r[1] for r in views]), np.array([r[2] for r in views])
    mean = np.exp(2j*boxes[:, 4]).mean()
    center = np.median(boxes[:, :2], axis=0)
    scatter = np.linalg.norm(boxes[:, :2]-center, axis=1)
    if (abs(mean) < .93 or scatter.max() > .85
            or np.linalg.norm(cameras[:, None]-cameras, axis=2).max() < 3.):
        raise Rejected("unstable pose")
    length, width = np.median(boxes[:, 2:4], axis=0)
    ground = plane[2]+(center-xy)@plane[:2]
    # Silhouette bounds include the side walls. Use length to set scale, not
    # separate axis stretch. Width is used only as a consistency check.
    if not (3.65 <= length <= 5.65 and 1.5 <= width <= 3.1):
        raise Rejected("size")
    return dict(center=[*center, ground], slope=plane[:2].tolist(), length=length,
                mask_width=width, yaw=float(.5*np.angle(mean)), spread=scatter.max(),
                gi=[r[0] for r in views], heading="axis only, modulo pi")


def main():
    import colmap_io
    import building_instances as bi

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("m2", "m4", "model", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    model = colmap_io.ColmapModel(a.model, colmap_io._read_images_bin(a.model/"images.bin"),
                                  colmap_io._read_cameras_bin(a.model/"cameras.bin"), {})
    v, f, entry, matrix = bi.load_mesh_entry(a.m2/"input/L1_mesh_manifest.json", "A")
    with bi.load_attributes(a.m2/"vote_aug/A_04_mesh_attributes.npz", f) as attrs:
        road = (attrs["label_id"] == 2) & (attrs["evidence_type"] == 1)
        car = attrs["label_id"] == 7
    centroids = v[f].mean(axis=1)
    pavement = centroids[road]
    tree = cKDTree(pavement[:, :2])
    frames = rows(a.m2/"input/L1_frames_aug.csv")
    train = {int(r["global_index"]):r['relative_path'] for r in frames
             if r['split']=='train' and int(r['global_index'])%5 != 0}
    if len(train)!=len(frames):
        raise Rejected("unexpected split")
    groups = {r['instance_id']:r['cluster_id'] for r in rows(a.m4/'clusters/instance_clusters.csv')}
    by_id = defaultdict(list)
    for r in rows(a.m4/"clusters/deduplicated_views.csv"):
        gi = int(r['global_index'])
        if r['split']!='train' or train.get(gi)!=r['filename']:
            raise Rejected("split violation")
        if r['dedup_status']=='unique' and r['decision']=='accept':
            by_id[r["instance_id"]].append(r)
    rejected, proposed, exclusions = {}, [], {}
    for iid, cluster in groups.items():
        if cluster != groups['A_v33']:
            continue
        src = a.m2/"instances_aug/instances"/iid/"source_faces.csv"
        idx = np.loadtxt(src, skiprows=1, dtype=int, ndmin=1)
        if (idx<0).any() or not car[idx].all():
            raise Rejected("foreign source face")
        xy = centroids[idx, :2].mean(axis=0)
        try:
            plane = terrain(pavement[tree.query_ball_point(xy, 9.)], xy)
            views = []
            for r in by_id[iid]:
                if r["source_face_ids"] != ";".join(map(str,idx)):
                    raise RuntimeError("different source faces")
                try:
                    box, camera = fit_view(r, a.m4/"vehicle", model, matrix, xy, plane)
                except Rejected as err:
                    exclusions[r["mask_file"]] = str(err)
                    continue
                gi = int(r["global_index"])
                if gi in {v[0] for v in views}:
                    raise RuntimeError("duplicate view")
                views.append((gi, box, camera))
            pose = fit_group(views, xy, plane)
            proposed.append(dict(instance=iid, **pose))
        except Rejected as err:
            rejected[iid] = str(err)
    accepted = []
    for item in sorted(proposed, key=lambda p:(-len(p["gi"]), p["spread"])):
        if any(np.linalg.norm(np.subtract(item["center"], p["center"])) < 2.4 for p in accepted):
            rejected[item["instance"]] = "near duplicate"
        else:
            accepted.append(item)
    report = dict(mesh_digest=entry["digest"], frame="terra_local_metric", cluster=groups["A_v33"],
                  method="experimental silhouette scale and pavement plane, axis modulo pi",
                  accepted=accepted, rejected=rejected, mask_exclusions=exclusions)
    with a.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(len(accepted), "placements,", len(rejected), "rejected")


if __name__ == "__main__":
    main()
