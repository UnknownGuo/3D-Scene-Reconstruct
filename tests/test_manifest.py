#!/usr/bin/env python3
"""T05 regression: manifest identity, split freeze and ambiguity rejection."""
import csv
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
import manifest_io as mio  # noqa: E402


class FakeModel:
    def __init__(self, names):
        self.images = {i + 1: {"name": n, "camera_id": 1} for i, n in enumerate(names)}


def _write_manifest(root, rows):
    path = Path(root) / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def _rows(n=1451):
    rows = []
    for i in range(n):
        split = "train" if i < 1175 else ("val" if i < 1311 else "test")
        rows.append({"global_index": i, "flight": "F1",
                     "filename": f"DJI_{i:04d}.JPG", "split": split,
                     "x": 0, "y": 0, "z": 0, "gimbal_pitch": 0,
                     "in_region_A": 1, "in_region_B": 0})
    return rows


def test_freeze_counts():
    with tempfile.TemporaryDirectory() as td:
        rows = _rows()
        path = _write_manifest(td, rows)
        frames, audit = mio.freeze_region(path, FakeModel([r["filename"] for r in rows]), "A")
        assert len(frames) == 1451, len(frames)
        assert audit["splits"] == {"train": 1175, "val": 136, "test": 140}, audit
        assert audit["missing_model_images"] == 0
        out = Path(td) / "out"
        fp, sel, ap, sp = mio.write_outputs(out, frames, audit)
        fp, sel, ap, sp = Path(fp), Path(sel), Path(ap), Path(sp)
        assert fp.exists() and sel.exists() and ap.exists() and sp.exists()
        assert len(list(csv.DictReader(open(fp)))) == 1451
        assert len(list(csv.DictReader(open(sel)))) == 1175
        print("PASS freeze_counts", audit["splits"])


def test_duplicate_index_rejected():
    with tempfile.TemporaryDirectory() as td:
        rows = _rows(3)
        rows[1]["global_index"] = rows[0]["global_index"]
        path = _write_manifest(td, rows)
        try:
            mio.load_manifest(path)
        except ValueError as e:
            assert "duplicate global_index" in str(e)
            print("PASS duplicate_index")
        else:
            raise AssertionError("duplicate global_index accepted")


def test_ambiguous_basename_rejected():
    with tempfile.TemporaryDirectory() as td:
        rows = _rows(2)
        rows[1]["flight"] = "F2"
        rows[1]["filename"] = rows[0]["filename"]
        path = _write_manifest(td, rows)
        try:
            mio.freeze_region(path, FakeModel([rows[0]["filename"]]), "A")
        except ValueError as e:
            assert "ambiguous basename" in str(e)
            print("PASS ambiguous_basename")
        else:
            raise AssertionError("ambiguous basename accepted")


def test_empty_flight_and_split_rejected():
    with tempfile.TemporaryDirectory() as td:
        for field, value, needle in [("flight", "", "empty flight"),
                                     ("split", "holdout", "invalid split")]:
            rows = _rows(2)
            rows[0][field] = value
            path = _write_manifest(td, rows)
            try:
                mio.load_manifest(path)
            except ValueError as e:
                assert needle in str(e), (field, e)
            else:
                raise AssertionError(f"bad {field} accepted")
        print("PASS invalid_fields")


def test_missing_and_extra_reported():
    with tempfile.TemporaryDirectory() as td:
        rows = _rows(3)
        path = _write_manifest(td, rows)
        # model has one extra and misses one manifest row
        model = FakeModel([rows[0]["filename"], rows[1]["filename"], "EXTRA.JPG"])
        frames, audit = mio.freeze_region(path, model, "A")
        assert len(frames) == 2
        assert audit["missing_model_images"] == 1
        assert audit["extra_manifest_images"] == 1
        assert audit["extra_sample"] == ["F1/" + rows[2]["filename"]]
        assert audit["extra_model_images"] == 1
        assert audit["extra_model_sample"] == ["EXTRA.JPG"]
        print("PASS missing_extra", audit["missing_sample"], audit["extra_sample"], audit["extra_model_sample"])


if __name__ == "__main__":
    test_freeze_counts()
    test_duplicate_index_rejected()
    test_ambiguous_basename_rejected()
    test_empty_flight_and_split_rejected()
    test_missing_and_extra_reported()
    print("ALL_PASS")
