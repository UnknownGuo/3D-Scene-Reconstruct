"""Signed synthetic inputs used by the stage and recovery integration tests."""
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from coreio import load, save, sha
from scene_pipeline.stereo import command


def feature_inputs(root, source, rows):
    """Minimal closed COLMAP tables for the simulated matching and handoff tests."""
    from cameragroups import feature_record

    db = root / "matches.db"
    with closing(sqlite3.connect(db)) as c, c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS cameras(camera_id INTEGER PRIMARY KEY, model INTEGER,
            width INTEGER, height INTEGER, prior_focal_length INTEGER, params BLOB);
        CREATE TABLE IF NOT EXISTS images(image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER);
        CREATE TABLE IF NOT EXISTS keypoints(image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);
        CREATE TABLE IF NOT EXISTS descriptors(image_id INTEGER PRIMARY KEY, type INTEGER, rows INTEGER,
            cols INTEGER, data BLOB);
        DELETE FROM cameras;
        DELETE FROM images;
        DELETE FROM keypoints;
        DELETE FROM descriptors;
        INSERT INTO cameras VALUES(1, 2, 256, 192, 0, zeroblob(32));
        """)
        for i, row in enumerate(rows, 1):
            c.execute("INSERT INTO images VALUES(?, ?, 1)", (i, row["name"]))
            c.execute("INSERT INTO keypoints VALUES(?, 18, 6, zeroblob(432))", (i,))
            c.execute("INSERT INTO descriptors VALUES(?, 0, 18, 128, zeroblob(2304))", (i,))
    record = feature_record(db, rows, "CameraMode.SINGLE")
    save(root / "features.json", dict(record, source=source))
    return record["feature_data"]


def matched_db(root):
    p = root / "matches.db"
    with closing(sqlite3.connect(p)) as c:
        c.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE matches(pair_id INTEGER PRIMARY KEY, rows INTEGER);
        CREATE TABLE two_view_geometries(pair_id INTEGER PRIMARY KEY, rows INTEGER);
        INSERT INTO matches VALUES(2147483649, 18);
        INSERT INTO two_view_geometries VALUES(2147483649, 15);
        """)
    import pycolmap as pc
    source = load(root / "source.json")
    # Receipt-only tests have an empty input index. Use a real, readable
    # one-view COLMAP component for the stand-in solver in those cases.
    names = [f["name"] for f in source["files"] if f.get("role") == "model"] or ["fixture.jpg"]
    rows = [dict(name=n, camera=0, w=256, h=192) for n in names]
    data = feature_inputs(root, source["digest"], rows)
    save(root / "matches.json", dict(database=sha(p), source=source["digest"], feature_data=data,
                                     features_sha=sha(root / "features.json"), verified15=1, tested=1))
    folder = root / "sparse/0"
    folder.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        write_cameras(Path(work), names)
        pc.Reconstruction(work).write_binary(folder)
    files = {str(f.relative_to(root)): sha(f) for f in folder.iterdir()}
    record = dict(source=source["digest"], matches_sha=sha(root / "matches.json"), index=0,
                  model_counts={"0": len(names)}, registered=len(names), files=files)
    save(root / "sparse/manifest.json", record)
    save(root / "models.json", record)


def depth_job(root, program=None):
    engine = program or Path(__file__)
    flag = root / "dense_plan.json"
    spec = load(flag)
    if "binary" not in spec:
        spec.update(binary=sha(engine), iterations=3, samples=12)
        save(flag, spec)
    return dict(exit=0, cmd=command(engine, root / "mvs", spec["iterations"], spec["samples"]),
                binding=dict(plan=sha(flag), binary=sha(engine)))


def semantic_job(root, images, height, width):
    """Write complete empty detections with bound frame identities and sidecars."""
    import numpy as np
    from coreio import fingerprint
    folder = root / "masks"
    binding = dict(names=images)
    key = fingerprint(binding)
    save(folder / "binding.json", binding)
    rows = []
    for name, digest in images.items():
        mask = folder / (Path(name).stem + ".npz")
        np.savez(mask, name=name, input_sha=digest, binding=key, rgb_shape=[height, width, 3],
                 dets="[]", p=np.zeros((7, 2, 2), dtype=np.uint8))
        rows.append(dict(name=name, sha256=sha(mask), counts={}))
        save(mask.with_suffix(".npz.receipt.json"),
             dict(name=name, input_sha=digest, source=key, sha256=sha(mask)))
    save(root / "semantic.json", dict(source=key, frames=rows, counts={}))
    return rows


def write_cameras(metric, names):
    metric.mkdir(exist_ok=True)
    (metric / "cameras.txt").write_text("1 SIMPLE_RADIAL 256 192 240 128 96 0\n")
    (metric / "points3D.txt").touch()
    rows = [f"{i+1} 0 1 0 0 {-i%3-2} {i//3} 40 1 {n}\n\n" for i, n in enumerate(names)]
    (metric / "images.txt").write_text("".join(rows))


def write_metric(root, names):
    metric = root / "metric"
    write_cameras(metric, names)
    save(root / "alignment.json", dict(model_sha=sha(root / "models.json"),
         source=load(root / "source.json")["digest"], registered=len(names), projection={},
         hashes={p.name:sha(p) for p in metric.iterdir()}))
