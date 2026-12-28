"""Signed synthetic inputs used by the stage and recovery integration tests."""
import sqlite3
from contextlib import closing
from pathlib import Path

from coreio import load, save, sha
from scene_pipeline.stereo import command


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
    save(root / "matches.json", dict(database=sha(p), source=load(root / "source.json")["digest"],
                                     verified15=1, tested=1))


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


def write_metric(root, names):
    metric = root / "metric"
    metric.mkdir(exist_ok=True)
    (metric / "cameras.txt").write_text("1 SIMPLE_RADIAL 256 192 240 128 96 0\n")
    (metric / "points3D.txt").touch()
    rows = [f"{i+1} 0 1 0 0 {-i%3-2} {i//3} 40 1 {n}\n\n" for i, n in enumerate(names)]
    (metric / "images.txt").write_text("".join(rows))
    save(root / "alignment.json", dict(model_sha=sha(root / "models.json"),
         source=load(root / "source.json")["digest"], registered=len(names), projection={},
         hashes={p.name:sha(p) for p in metric.iterdir()}))
