"""For new runs only. One intrinsics ID per physical group, or explicit per-image mode."""
import os
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import mkdtemp

from coreio import require, save
from scene_pipeline.match_store import database_files, require_unsigned


def begin_features(db):
    """Under the survey lock, never append a new camera to a partial extraction."""
    require_unsigned(db)
    require(not os.path.lexists(db.parent / "features.json"), "existing feature receipt")
    # A terminated process can leave committed frames only in its WAL. Keep
    # the entire unissued family for inspection. Never replay it into a new DB.
    previous = [path for path in database_files(db) if path.exists()]
    if previous:
        archive = Path(mkdtemp(dir=db.parent, prefix=".unsigned-features-"))
        for path in previous:
            path.rename(archive / path.name)


def check_groups(db, seq, groups):
    """Compare the physical camera assignment to the actual closed native output."""
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        cameras = {name: (camera, width, height) for name, camera, width, height in conn.execute(
            "SELECT name, camera_id, width, height FROM images JOIN cameras USING(camera_id)")}
        frames = dict(conn.execute(
            "SELECT name, keypoints.rows FROM images JOIN keypoints USING(image_id)"))
    require(len(seq) == len(cameras) and cameras.keys() == frames.keys() == {r["name"] for r in seq},
            "incomplete features")
    require(all(cameras[r["name"]][1:] == (r["w"], r["h"]) for r in seq),
            "image group assigned wrong dimensions")
    assigned = {key: {cameras[name][0] for name in names} for key, names in groups.items()}
    require(all(len(ids) == 1 for ids in assigned.values())
            and len({row[0] for row in cameras.values()}) == len(groups), "intrinsics group collision")
    return frames, {key: next(iter(ids)) for key, ids in assigned.items()}


def extract_new(db, photos, seq, *, by_group=False):
    import pycolmap as pc

    begin_features(db)
    groups = defaultdict(list)
    for row in seq:
        groups[row["camera"]].append(row["name"])
    options = pc.FeatureExtractionOptions(num_threads=8, max_image_size=1600)
    options.sift.max_num_features = 3200
    common = dict(extraction_options=options, device=pc.Device.cpu)
    if by_group:
        for _, names in sorted(groups.items()):
            pc.extract_features(db, photos, image_names=names, camera_mode=pc.CameraMode.SINGLE, **common)
        mode = "grouped"
    else:
        camera = pc.CameraMode.SINGLE if len(groups) == 1 else pc.CameraMode.PER_IMAGE
        pc.extract_features(db, photos, camera_mode=camera, **common)
        if camera == pc.CameraMode.PER_IMAGE:
            groups = {r["name"]: [r["name"]] for r in seq}
        mode = str(camera)
    frames, mapping = check_groups(db, seq, groups)
    record = dict(frames=frames, camera=mode, pycolmap=pc.__version__)
    if by_group:
        record["group_to_camera"] = mapping
    return record


def grouped(db, photos, seq):
    return extract_new(db, photos, seq, by_group=True)


def prepare(root, src):
    seq = [r for r in src["files"] if r["role"] == "model"]
    if (root / "features.json").exists() or len({t["camera"] for t in seq}) < 2:
        return
    start = time.time()
    out = grouped(root / "matches.db", root / "photos", seq)
    save(root / "features.json", dict(out, source=src["digest"], sec=time.time() - start))
