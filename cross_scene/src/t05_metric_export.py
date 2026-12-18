#!/usr/bin/env python3
"""Export metric-aligned sparse model by transforming the TEXT model.

world' = scale * R @ world + t  =>  camera:  R_cfW' = R_cfW @ R.T,
t_cfW' = scale * (R @ t_cfW) + t_vec.  points3D xyz transformed directly.
Verification: transformed camera centres vs frozen RTK xy (median < 1 m).
"""
import json, sys
from pathlib import Path
import numpy as np


def q_to_R(qw, qx, qy, qz):
    R = np.array([[1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
                  [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
                  [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)]])
    return R


def R_to_q(M):
    tr = M[0, 0] + M[1, 1] + M[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1) * 2
        return (0.25*s, (M[2, 1]-M[1, 2])/s, (M[0, 2]-M[2, 0])/s, (M[1, 0]-M[0, 1])/s)
    i = int(np.argmax(np.diag(M)))
    if i == 0:
        s = np.sqrt(1 + M[0, 0] - M[1, 1] - M[2, 2]) * 2
        return ((M[2, 1]-M[1, 2])/s, 0.25*s, (M[0, 1]+M[1, 0])/s, (M[0, 2]+M[2, 0])/s)
    if i == 1:
        s = np.sqrt(1 + M[1, 1] - M[0, 0] - M[2, 2]) * 2
        return ((M[0, 2]-M[2, 0])/s, (M[0, 1]+M[1, 0])/s, 0.25*s, (M[1, 2]+M[2, 1])/s)
    s = np.sqrt(1 + M[2, 2] - M[0, 0] - M[1, 1]) * 2
    return ((M[1, 0]-M[0, 1])/s, (M[0, 2]+M[2, 0])/s, (M[1, 2]+M[2, 1])/s, 0.25*s)


def main(run: Path, frz_path: Path):
    al = json.loads((run / "alignment.json").read_text())
    R = np.array(al["R"]); sc = float(al["scale"]); t = np.array(al["t"])
    frz = json.loads(frz_path.read_text())
    pos = {p["rel_path"].replace("/", "__"): (p["x"], p["y"]) for p in frz["photos"] if p["group"] == "modeling"}
    src = run / "sparse_best_txt"
    dst = run / "sparse_metric_txt"
    dst.mkdir(exist_ok=True)
    (dst / "cameras.txt").write_text((src / "cameras.txt").read_text())
    img_lines = [l for l in (src / "images.txt").read_text().splitlines()
                 if l.strip() and not l.startswith("#")]
    out_lines = []
    devs = []
    for i in range(0, len(img_lines), 2):
        head, track = img_lines[i], img_lines[i+1] if i+1 < len(img_lines) else ""
        f = head.split()
        if len(f) < 10:
            continue
        qw, qx, qy, qz = map(float, f[1:5])
        tvec = np.array(list(map(float, f[5:8])))
        Rc = q_to_R(qw, qx, qy, qz)
        c = -Rc.T @ tvec              # camera centre in old world
        c2 = sc * (R @ c) + t         # centre in metric world
        Rc2 = Rc @ R.T
        q2 = R_to_q(Rc2)
        t2 = -Rc2 @ c2
        f[1:8] = [f"{q2[0]:.12g}", f"{q2[1]:.12g}", f"{q2[2]:.12g}", f"{q2[3]:.12g}",
                  f"{t2[0]:.9g}", f"{t2[1]:.9g}", f"{t2[2]:.9g}"]
        out_lines.append(" ".join(f))
        out_lines.append(track)
        cchk = c2
        if f[-1] in pos:
            devs.append(np.hypot(cchk[0]-pos[f[-1]][0], cchk[1]-pos[f[-1]][1]))
    (dst / "images.txt").write_text("\n".join(out_lines) + "\n")
    pts = []
    for ln in (src / "points3D.txt").read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        f = ln.split()
        if len(f) < 6:
            continue
        xyz = np.array(list(map(float, f[1:4])))
        xyz2 = sc * (R @ xyz) + t
        f[1:4] = [f"{xyz2[0]:.9g}", f"{xyz2[1]:.9g}", f"{xyz2[2]:.9g}"]
        pts.append(" ".join(f))
    (dst / "points3D.txt").write_text("\n".join(pts) + "\n")
    # rotation round-trip check on first 20 images
    worst = 0.0
    for i in range(0, min(40, len(img_lines)), 2):
        f = img_lines[i].split()
        if len(f) < 10:
            continue
        Rc = q_to_R(*map(float, f[1:5]))
        Rc2b = q_to_R(*R_to_q(Rc @ R.T) )
        worst = max(worst, float(np.abs(Rc2b - Rc @ R.T).max()))
    print(f"  quat round-trip max err = {worst:.2e}")
    if devs:
        print(f"metric model -> {dst}; cam-vs-RTK dev P50={np.median(devs):.3f} m "
              f"P90={np.percentile(devs, 90):.3f} m (n={len(devs)})")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
