import json
import struct

import numpy as np
import pytest

from scratch.m3.refine.fusion_blocks import (
    blocks,
    covisibility,
    digest,
    publish,
    read_tracks,
    validate_product,
    verify_blocks,
)


def test_graph_reads_exact_train_identities(tmp_path):
    p = tmp_path / "images.bin"
    with p.open("wb") as f:
        f.write(struct.pack("<Q", 3))
        for name, points in [
            (b"c", [90, 91]),
            (b"a", [4, -1, 90]),
            (b"b", [4, 90, 91]),
        ]:
            f.write(bytes(64) + name + b"\0" + struct.pack("<Q", len(points)))
            for k in points:
                f.write(struct.pack("<ddq", 1.0, 1.0, k))
    tracks = read_tracks(p, ["a", "b", "c"])
    np.testing.assert_array_equal(
        covisibility(tracks), [[0, 2, 1], [2, 0, 2], [1, 2, 0]]
    )
    with pytest.raises(ValueError, match="identities"):
        read_tracks(p, ["a", "b", "d"])
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError, match="keypoint"):
        read_tracks(p, ["a", "b", "c"])


def test_covisible_batches_primary_disjoint_halo_overlaps():
    a = np.ones((16, 16), np.int32)
    a[:8, :8] += 9
    a[8:, 8:] += 9
    np.fill_diagonal(a, 0)
    b = blocks(a, primary=8, capacity=11)
    verify_blocks(b, len(a), 11)
    assert {tuple(x["primary"]) for x in b} == {tuple(range(8)), tuple(range(8, 16))}
    assert all(len(x["context"]) == 3 and x["min_neighbors"] == 10 for x in b)
    assert all(x["kept_top_mass"] > 0.9 for x in b)
    with pytest.raises(ValueError):
        verify_blocks(b, 16, 10)
    with pytest.raises(ValueError):
        verify_blocks(b + b, 16, 11)
    with pytest.raises(ValueError):
        verify_blocks(b[:1], 16, 11)
    b[0]["context"] = [b[0]["primary"][0]]
    with pytest.raises(ValueError):
        verify_blocks(b, 16, 11)
    with pytest.raises(ValueError):
        blocks(np.zeros((6, 6)), 3, 5)


def test_resume_requires_bound_artifacts(tmp_path):
    path = tmp_path / "fused.ply"
    path.write_bytes(b"baseline")
    metadata = dict(plan="frozen", block="b00")
    record = dict(
        cloud=path.name, artifacts={path.name: digest(path)}, binding=metadata
    )
    marker = tmp_path / "b00.done.json"
    publish(marker, record)
    validate_product(tmp_path, json.loads(marker.read_text()), metadata)
    with pytest.raises(FileExistsError):
        publish(marker, record)
    with pytest.raises(ValueError, match="binding"):
        validate_product(tmp_path, record, dict(metadata, block="b01"))
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="changed"):
        validate_product(tmp_path, record, metadata)
