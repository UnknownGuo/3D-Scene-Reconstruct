"""Tie model-image bytes to the exact camera model used for dense stereo."""

import hashlib
from pathlib import Path

from coreio import load, require, sha, save
from .stereo import command
from .receipts import successful


def metric_hashes(folder):
    """COLMAP prefers binary to text. Accept one complete, unambiguous representation."""
    require(folder.is_dir(), "missing metric model")
    entries = sorted(folder.iterdir())
    require(all(p.is_file() and not p.is_symlink() for p in entries), "invalid metric file")
    stems = {"cameras", "images", "points3D"}
    kinds = stems | {"frames", "rigs"}
    formats = {p.suffix for p in entries if p.stem in kinds and p.suffix in (".bin", ".txt")}
    require(len(formats) == 1 and stems <= {p.stem for p in entries if p.suffix in formats},
            "ambiguous or incomplete metric model")
    return {p.name: sha(p) for p in entries}


def verify_metric(folder, expected):
    current = metric_hashes(folder)
    require(current == expected, "metric files missing or changed")
    return current


def calibration(mvs):
    folder = mvs / "sparse"
    files = {
        p.name: sha(p)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix in (".txt", ".bin")
    }
    require(
        any(
            all(name + suffix in files for name in ("cameras", "images", "points3D"))
            for suffix in (".bin", ".txt")
        ),
        "incomplete undistorted calibration",
    )
    return files


def verify_calibration(root):
    receipt = load(root / "undistorted.json")
    require(
        receipt.get("calibration") and receipt["calibration"] == calibration(root / "mvs"),
        "missing or changed undistorted calibration, use a new batch",
    )


def dense_sources(root):
    return {name: sha(root / name) for name in ("undistorted.json", "depth.json")}


def checked_depth(root):
    data = load(root / "depth.json")
    require(successful(data.get("execution")), "missing or unsuccessful depth execution")
    event = data["execution"]
    flag = root / "dense_plan.json"
    spec = load(flag)
    cmd = event.get("cmd")
    require(isinstance(cmd, list) and len(cmd) >= 4 and all(isinstance(x, str) for x in cmd),
            "missing stereo command")
    binary, workspace = Path(cmd[0]), Path(cmd[3])
    require(binary.is_file() and sha(binary) == spec.get("binary"), "changed stereo binary")
    require(cmd == command(binary, workspace, spec["iterations"], spec["samples"]),
            "changed stereo parameters")
    if "binding" in event:
        require(event["binding"] == dict(plan=sha(flag), binary=spec["binary"]),
                "changed depth execution binding")
    # For an archived pre-binding command, require the exact camera workspace.
    # A read-only mount alias is acceptable only if it exposes the same inputs.
    for name in ("stereo", "images", "sparse"):
        require(not (root / "mvs" / name).is_symlink(), "split stereo workspace")
    if workspace != root / "mvs":
        require(workspace.is_absolute() and all(
            (workspace / name).is_dir() and (root / "mvs" / name).is_dir()
            and (workspace / name).samefile(root / "mvs" / name)
            for name in ("stereo", "images", "sparse")), "foreign stereo workspace")
    return data


FUSION_INPUTS = ("mvs", "fusion.json", "dense_plan.json", "depth.json", "undistorted.json",
                 "source.json", "alignment.json")
OBSERVATION_INPUTS = (*FUSION_INPUTS, "semantic.json", "masks")


def fusion_workspace(root, *, semantic=False, pending_parent=None):
    """An explicit handoff or any linked input commits the entire group to one owner."""
    seen = set()
    shared_keys = OBSERVATION_INPUTS if semantic else FUSION_INPUTS
    require(root == root.resolve(), "unverified batch directory")
    while True:
        require(root not in seen, "cyclic fusion handoff")
        seen.add(root)
        records = [root / name for name in ("structure.json", "variant.json", "surface.json")
                   if (root / name).exists() or (root / name).is_symlink()]
        require(len(records) <= 1 and all(r.is_file() and not r.is_symlink() for r in records),
                "ambiguous fusion parent")
        record = load(records[0]) if records else {}
        require(isinstance(record, dict), "invalid handoff")
        if pending_parent is not None:
            # Structure producer links its inputs first and publishes structure.json last.
            require(semantic and not records and pending_parent.parent == root.parent,
                    "invalid pending parent")
            record = {"parent": str(pending_parent)}
            pending_parent = None
        shared = {name for name in shared_keys if (root / name).is_symlink()}
        paired = root / "link.json"
        if paired.exists() or paired.is_symlink():
            # paired.start inherits the complete sparse survey and alignment.
            # All dense/semantic assets must be local in this layout.
            from .sparse import verify_dense_inputs
            require(not records and "parent" not in record and shared == {"alignment.json"},
                    "split paired fusion workspace")
            verify_dense_inputs(root)
            shared.clear()
        if "parent" not in record and not shared:
            owner = root / "mvs"
            require(owner.is_dir() and all(not (owner / name).is_symlink()
                    for name in ("images", "stereo", "sparse")), "split fusion workspace")
            return owner
        name = record.get("parent")
        require(isinstance(name, str) and name, "invalid fusion parent")
        parent = root.parent / name
        require(parent.parent == root.parent and parent.resolve() == parent
                and parent.is_dir() and parent not in seen, "foreign or cyclic fusion parent")
        for key in shared_keys:
            link = root / key
            require(link.is_symlink() and link.parent / link.readlink() == parent / key,
                    "inconsistent fusion parent: " + key)
        if "source" in record:
            source = parent / "source.json"
            require(source.is_file() and record["source"] == load(source)["digest"],
                    "different parent source")
        root = parent


def fusion_selection(model, names):
    """Validate the exact registered multiset, returning a digest of the same bytes."""
    cfg = model / "stereo/fusion.cfg"
    require(cfg.is_file() and cfg.resolve() == cfg, "missing or linked fusion selection")
    payload = cfg.read_bytes()
    # Match COLMAP's getline delimiter. splitlines() also accepts vertical tabs, etc.
    rows = payload.decode("utf-8").removesuffix("\n").split("\n")
    table = [row.removesuffix("\r") for row in rows]
    require(names and all(isinstance(n, str) and n and n == n.strip() for n in names)
            and len(names) == len(set(names)) and sorted(table) == sorted(names),
            "different frame selection")
    return hashlib.sha256(payload).hexdigest()


def verify_fusion(root, receipt):
    require(successful(receipt.get("execution")), "missing or unsuccessful fusion execution")
    require(receipt.get("params") == sha(root / "dense_plan.json"), "changed fusion plan")
    require(receipt.get("inputs") == dense_sources(root), "changed dense sources")
    require(type(receipt.get("points")) is int and receipt["points"] > 0, "invalid fusion count")
    model = fusion_workspace(root)
    config = fusion_selection(model, load(root / "dense_plan.json")["images"])
    if "selection" in receipt:
        require(receipt["selection"] == config, "changed fusion selection")
    cloud = model / "fused.ply"
    require(cloud.is_file() and cloud.resolve() == cloud and sha(cloud) == receipt.get("cloud"),
            "changed fused cloud")
    if "visibility" in receipt or "storage" in receipt:
        vis = cloud.with_suffix(".ply.vis")
        require(vis.is_file() and vis.resolve() == vis and sha(vis) == receipt.get("visibility"),
                "changed fusion visibility")


def publish_fusion(root, *, params, inputs, execution, points, cloud, selection, **extra):
    """One final receipt for native and mapped fusion. Compare with pre-run inputs."""
    receipt = dict(params=params, inputs=inputs, execution=execution, points=points, cloud=cloud,
                   selection=selection, **extra)
    checked_depth(root)
    verify_fusion(root, receipt)
    save(root / "fusion.json", receipt)
