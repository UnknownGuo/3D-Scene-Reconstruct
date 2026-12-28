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
