"""Assemble one site from frozen object-exchange receipts. No photo or GPU inference stages."""

import argparse
import os
from pathlib import Path

from scene_pipeline.lod22.snapshot import Inputs
from scene_pipeline.welded.release import Tools, publish


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True)
    parser.add_argument("--title", help="scene label, defaults to the site key")
    parser.add_argument(
        "--stage",
        type=int,
        required=True,
        choices=[1, 2],
        help="1 keeps the complete LoD1 roster, 2 applies reviewed LoD2.2 decisions",
    )
    for name in ("terrain", "base", "objects"):
        parser.add_argument(
            "--" + name, required=True, type=Path, help="root containing SITE/ready.json"
        )
    parser.add_argument("--lod22", type=Path, help="replacement root with SITE/decisions.json")
    parser.add_argument("--geo-transform", type=Path, required=True)
    parser.add_argument(
        "--dest", type=Path, required=True, help="output parent, SITE must not exist"
    )
    parser.add_argument(
        "--rt-python", required=True, help="interpreter with the Sionna RT 2.2 runtime"
    )
    parser.add_argument("--blender", default=os.environ.get("RECON_BLENDER", "blender"))
    parser.add_argument(
        "--trace-root",
        type=Path,
        default=os.environ.get("P12_TRACE_ROOT"),
        help="optional private provenance directory outside --dest",
    )
    args = parser.parse_args(argv)
    if (args.stage == 2) != (args.lod22 is not None):
        parser.error("--lod22 is required exactly for stage 2")
    inputs = Inputs(
        site=args.site,
        title=args.title or args.site,
        terrain=args.terrain,
        base=args.base,
        objects=args.objects,
        geo_transform=args.geo_transform,
        lod22=args.lod22,
    )
    print(
        publish(inputs, args.dest, Tools(args.blender, args.rt_python), trace_root=args.trace_root)
    )


if __name__ == "__main__":
    main()
