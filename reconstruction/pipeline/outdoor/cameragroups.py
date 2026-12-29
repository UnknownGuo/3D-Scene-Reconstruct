"""For new runs only. One intrinsics ID per physical group, or explicit per-image mode."""
import hashlib
import os
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import mkdtemp

from coreio import fingerprint, require, save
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


def check_payloads(row):
    """Validate COLMAP's SQLite wire format before hashing or calling the matcher."""
    count, key_cols, keys, kind, _, desc_cols, descriptors = row[8:]
    # COLMAP reads XY, similarity or affine keypoints as row-major float32.
    # The pinned SIFT extractor emits type 0 with 128 uint8 values per row.
    require(key_cols in (2, 4, 6), "invalid keypoint feature payload layout")
    require(kind == 0 and desc_cols == 128, "invalid SIFT feature payload layout")
    for data, stride in ((keys, key_cols * 4), (descriptors, desc_cols)):
        # Native blank images use SQL NULL. An empty BLOB also represents zero rows.
        require((count == 0 and data is None) or
                (isinstance(data, bytes) and len(data) == count * stride),
                "invalid feature payload length")


def feature_tables(db):
    """Digest stable COLMAP inputs, excluding match results and SQLite bookkeeping."""
    # A regular nonempty WAL must be read through SQLite during a matching retry.
    # Avoid creating sidecars for an already closed input.
    journals = [db.with_name(db.name + suffix) for suffix in ("-wal", "-journal")]
    uri = db.as_uri() + "?mode=ro"
    if not any(path.exists() and path.stat().st_size for path in journals):
        uri += "&immutable=1"
    cameras, frames, records = {}, {}, []
    try:
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            rows = conn.execute("""
                SELECT i.image_id, i.name, i.camera_id, c.width, c.height,
                       c.model, c.prior_focal_length, c.params,
                       k.rows, k.cols, k.data, d.type, d.rows, d.cols, d.data
                FROM images i LEFT JOIN cameras c USING(camera_id)
                LEFT JOIN keypoints k USING(image_id) LEFT JOIN descriptors d USING(image_id)
                ORDER BY i.image_id
            """)
            for row in rows:
                _, name, camera, width, height = row[:5]
                require(None not in (width, height, row[8], row[12]), "incomplete features")
                require(type(row[8]) is int and type(row[12]) is int
                        and row[8] == row[12] >= 0, "inconsistent feature counts")
                check_payloads(row)
                cameras[name] = (camera, width, height)
                frames[name] = row[8]
                # Hash each BLOB immediately. Do not build a second database in memory.
                records.append([{"sha": hashlib.sha256(v).hexdigest()} if isinstance(v, bytes)
                                else v for v in row])
    except sqlite3.Error as exc:
        raise ValueError("unreadable feature database") from exc
    return cameras, frames, fingerprint(records)


def check_groups(db, seq, groups):
    """Compare the physical camera assignment to the actual native output."""
    cameras, frames, digest = feature_tables(db)
    require(len(seq) == len(cameras) and cameras.keys() == frames.keys() == {r["name"] for r in seq},
            "incomplete features")
    require(all(cameras[r["name"]][1:] == (r["w"], r["h"]) for r in seq),
            "image group assigned wrong dimensions")
    assigned = {key: {cameras[name][0] for name in names} for key, names in groups.items()}
    require(all(len(ids) == 1 for ids in assigned.values())
            and len({row[0] for row in cameras.values()}) == len(groups), "intrinsics group collision")
    return frames, {str(key): next(iter(ids)) for key, ids in assigned.items()}, digest


def image_groups(seq):
    groups = defaultdict(list)
    for row in seq:
        groups[row["camera"]].append(row["name"])
    return groups


def feature_record(db, seq, mode):
    groups = image_groups(seq)
    if mode != "grouped":
        expected = "CameraMode.SINGLE" if len(groups) == 1 else "CameraMode.PER_IMAGE"
        require(mode == expected, "wrong feature camera mode")
        if mode == "CameraMode.PER_IMAGE":
            groups = {r["name"]: [r["name"]] for r in seq}
    frames, mapping, digest = check_groups(db, seq, groups)
    record = dict(frames=frames, camera=mode, feature_data=digest)
    if mode == "grouped":
        record["group_to_camera"] = mapping
    return record


def verify_features(db, seq, receipt):
    """Reject a changed grouping, feature payload or JSON number type before signing."""
    actual = feature_record(db, seq, receipt.get("camera"))
    recorded = {key: receipt.get(key) for key in actual}
    require(fingerprint(actual) == fingerprint(recorded), "changed feature data or camera assignment")
    return actual["feature_data"]


def extract_new(db, photos, seq, *, by_group=False):
    import pycolmap as pc

    begin_features(db)
    groups = image_groups(seq)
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
        mode = str(camera)
    return dict(feature_record(db, seq, mode), pycolmap=pc.__version__)


def grouped(db, photos, seq):
    return extract_new(db, photos, seq, by_group=True)


def prepare(root, src):
    seq = [r for r in src["files"] if r["role"] == "model"]
    if (root / "features.json").exists() or len({t["camera"] for t in seq}) < 2:
        return
    start = time.time()
    out = grouped(root / "matches.db", root / "photos", seq)
    save(root / "features.json", dict(out, source=src["digest"], sec=time.time() - start))
