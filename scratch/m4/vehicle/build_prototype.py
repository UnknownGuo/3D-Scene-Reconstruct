#!/usr/bin/env python3
"""Build the M4 vehicle prototype JSON from a Hunyuan3D generation directory.

Reads <gen_dir>/generation.json (bounds = [[minx,miny,minz],[maxx,maxy,maxz]])
and writes the m4.vehicle.prototypes.v1 spec consumed by place_prototypes.py.
The generated shape is unscaled/unobserved: dimensions_m are the target
metric dims (conservative class default), model_dimensions_m are the raw
generated bounds; placement rescales per axis between the two.
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gen_dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prototype-id", required=True)
    p.add_argument("--dims", type=float, nargs=3, required=True,
                   metavar=("L", "W", "H"), help="target metric dims (length,width,height)")
    p.add_argument("--yaw", type=float, default=0.0)
    a = p.parse_args()

    meta = json.loads((a.gen_dir / "generation.json").read_text())
    b = meta["bounds"]
    dims = [float(b[1][i]) - float(b[0][i]) for i in range(3)]
    if any(d <= 0 for d in dims):
        raise ValueError("invalid generated bounds: %s" % b)
    glb = a.gen_dir / "raw.glb"
    if not glb.exists():
        raise FileNotFoundError(glb)
    spec = {"schema": "m4.vehicle.prototypes.v1",
            "prototypes": {"default": {
                "prototype_id": a.prototype_id,
                "model_path": str(glb.resolve()),
                "dimensions_m": [float(x) for x in a.dims],
                "model_dimensions_m": dims,
                "yaw_rad": float(a.yaw)}}}
    a.out.write_text(json.dumps(spec, indent=1))
    print(json.dumps({"prototype": a.prototype_id, "model_dims": [round(d, 3) for d in dims],
                      "target_dims": list(a.dims), "out": str(a.out)}))


if __name__ == "__main__":
    main()
