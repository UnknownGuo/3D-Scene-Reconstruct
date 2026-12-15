"""Frozen M3 regional vote. Run as python -m scratch.m3.regional from the repo."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from scratch.m3.merge_seg import digest, merge
from scratch.m3.train_workspace import check_queue


ATTR = "A_04_mesh_attributes.npz"


def compare(baseline, actual, report):
    with np.load(baseline, allow_pickle=False) as old, np.load(actual, allow_pickle=False) as new:
        if not {"label_id", "face_order_sha1", "evidence_type", "weight_best"} <= set(old.files):
            raise ValueError("incomplete M2 baseline")
        changed = [k for k in old.files if k not in new or old[k].dtype != new[k].dtype
                   or not np.array_equal(old[k], new[k])]
        record = dict(fields=old.files, changed=changed, baseline=digest(baseline),
                      actual=digest(actual))
    report.write_text(json.dumps(record, indent=2)+"\n")
    if changed:
        raise ValueError(f"M2 baseline differs in {changed}")
    return record


def prepare(root, region, out, vocab, config):
    inputs = root/"inputs"
    table = inputs/(region+".csv")
    selection = json.loads((inputs/"selection.json").read_text())["tables"][region]
    if digest(table) != selection["sha256"]:
        raise ValueError("frozen selection mismatch")
    if region == "A":
        check_queue(inputs, "A")
        sources = [root.parent/"m2/seg/A", root/"seg/A", root/"seg_rest/A"]
        manifest = root/"fullA/mesh_manifest.json"
    elif region == "L2":
        check_queue(inputs, "L2_fusion")
        sources = [root/"seg/A"]
        manifest = root/"L2/codex/mesh_manifest.json"
    else:
        raise ValueError(region)
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    view = out/"verified_seg"
    record = merge(table, sources, view, vocab, config)
    if record["frames"] != selection["rows"]:
        raise ValueError("incomplete selection")
    return dict(FRAMES_CSV=str(table), SEG_OUT=str(view), MESH_MANIFEST=str(manifest),
                VOTE_OUT=str(out/"vote"), INST_OUT=str(out/"instances"),
                SIONNA_OUT=str(out/"m2_proxy"), VOTE_REGIONS="A", REGIONS="A",
                VOTE_VOCAB_PROFILE="macro7", VOTE_TILE_M="100", VOTE_CHECKPOINT_EVERY="50")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("region", choices=["L2", "A"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--vocab-sha", required=True)
    ap.add_argument("--config-sha", required=True)
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if any((out/d).exists() for d in ("review", "instances", "m2_proxy", "complete.json")):
        raise FileExistsError("existing downstream products; choose a fresh directory")
    frozen = prepare(root, args.region, out, args.vocab_sha, args.config_sha)
    if args.preflight:
        print("verified", args.region, flush=True)
        return
    env = dict(os.environ, **frozen)
    def run(*args):
        subprocess.run([sys.executable, "-u", *args], env=env, check=True)

    run("pipeline/gate3_vote.py")
    raw = out/"vote"/ATTR
    run("pipeline/selftest.py", raw)
    if args.region == "L2":
        compare(root/"L2/codex/m2_vote"/ATTR, raw, out/"comparison.json")
    review = out/"review"
    run("pipeline/roof_evidence.py", env["MESH_MANIFEST"], out/"vote", review)
    env["VOTE_OUT"] = str(review)
    run("pipeline/selftest.py", review/ATTR)
    run("pipeline/building_instances.py")
    # M2 proxy for reproducibility only. Never use it as a calibrated RF scene.
    run("scratch/m2/make_sionna_scene.py")
    files = [raw, review/ATTR, out/"instances/A_building_index.csv",
             out/"m2_proxy/A_L1_scene.xml", out/"verified_seg/index.json"]
    (out/"complete.json").write_text(json.dumps(
        {"region": args.region, "outputs": {str(f.relative_to(out)): digest(f) for f in files}},
        indent=2)+"\n")


if __name__ == "__main__":
    main()
