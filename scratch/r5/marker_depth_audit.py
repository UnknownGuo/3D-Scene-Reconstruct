"""Evaluate hypotheses using local depth windows. Do not treat markers as labels."""
import csv
import hashlib
import os
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from a1_quads import QUADS, VIEWS, colmap_io  # noqa: E402
from a2_depth_windows import read_depth, classify_depth  # noqa: E402

BASE = Path("/home/guo/data2/colmap_dense")
MARKERS = {"A_center": [-4.5,339,-60], "B_center": [-38.9,393.4,-60],
           "playground": [-25.8,366.2,-108.3]}
for surface in ["A_south", "A_roof"]:
    for i, xyz in enumerate(QUADS[surface], 1):
        MARKERS[f"{surface}_{i}"] = xyz


def main():
    out = Path(os.environ.get("R5_MARKER_OUT", str(REPO / "runs/r5/review")))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in ("colmap80_2048", "target50_2048"):
        ws = BASE / case
        model = colmap_io.ColmapModel.load(str(ws / "sparse"))
        for name in VIEWS:
            path = ws / "stereo/depth_maps" / (name + ".geometric.bin")
            if not path.is_file():
                continue
            image = model.by_name[name]
            cam = model.camera_for_image(image)
            d = read_depth(str(path))
            h, w = d.shape
            if (h, w) != (cam["height"], cam["width"]):
                raise ValueError(f"depth dimensions disagree for {name}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            uv, z = model.project(image, np.asarray(list(MARKERS.values()), float))
            for k, (u, v), depth in zip(MARKERS, np.rint(uv).astype(int), z):
                inside = 0 <= u < w and 0 <= v < h and depth > 0
                a = d[max(0,v-5):v+6, max(0,u-5):u+6] if inside else np.array([])
                pos = a[np.isfinite(a) & (a > 0)]
                rows.append([case, name, k, u, v, round(float(depth), 3), len(pos),
                             round(float(np.median(pos)-depth), 3) if len(pos) else "",
                             classify_depth(inside, pos, depth), digest])
    if {r[1] for r in rows} != set(VIEWS):
        raise ValueError("missing depth for one or more pilot images")
    with (out / "marker_windows.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "image", "hypothesis", "u", "v", "camera_z_m",
                         "positive_pixels", "median_minus_z_m", "status_1m", "depth_sha256"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
