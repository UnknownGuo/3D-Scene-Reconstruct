#!/usr/bin/env python3
"""Crop the full-A fused cloud to the id18 ROI and write a Poisson-ready PLY."""
import numpy as np

PLY = r"D:\colmap_fullA\dense_2048\fused.ply"
OUT = r"D:\colmap_fullA\T14\target_fullA_roi.ply"
X0, X1 = -26.1, 17.2
Y0, Y1 = 328.9, 349.2
Z0, Z1 = -108.3, -27.4
PAD = 5.0


def main():
    with open(PLY, "rb") as f:
        header = b""
        while b"end_header" not in header:
            header += f.read(1)
        while True:
            ch = f.read(1)
            if ch in (b"\n", b""):
                break
        offset = f.tell()
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.fromfile(PLY, dtype=dt, offset=offset)
    m = ((arr["x"] >= X0 - PAD) & (arr["x"] <= X1 + PAD) &
         (arr["y"] >= Y0 - PAD) & (arr["y"] <= Y1 + PAD) &
         (arr["z"] >= Z0 - PAD) & (arr["z"] <= Z1 + PAD))
    P = arr[m]
    out_dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                       ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")])
    Q = np.empty(len(P), dtype=out_dt)
    for k in ("x", "y", "z", "nx", "ny", "nz"):
        Q[k] = P[k]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(Q)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property float nx\nproperty float ny\nproperty float nz\n"
              "end_header\n").encode("ascii")
    with open(OUT, "wb") as f:
        f.write(header)
        Q.tofile(f)
    print("wrote", OUT, len(Q), "points", "bytes", len(header) + Q.nbytes)


if __name__ == "__main__":
    main()
