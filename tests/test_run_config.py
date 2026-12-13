#!/usr/bin/env python3
"""T02 regression: config resolution and run metadata without side effects."""
import json
import os
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
import common  # noqa: E402


def _write_yaml(root, value):
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(value), encoding="utf-8")
    return path


def test_load_and_resolve():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = _write_yaml(root, {
            "project": {"name": "demo"},
            "paths": {"out": "old"},
            "gate3": {"vote": {"d0": 80.0}},
        })
        cfg = common.load_config(str(src))
        assert cfg["project"]["name"] == "demo"
        assert cfg["gate3"]["vote"]["d0"] == 80.0
        assert len(cfg["_config_sha256"]) == 64

        r = common.resolve_run(str(src), overrides={"gate3.vote.d0": 99.0},
                               run_id="t02")
        assert r["gate3"]["vote"]["d0"] == 99.0
        assert r["_run"]["run_id"] == "t02"
        assert r["_run"]["config_sha256"] == r["_config_sha256"]

        try:
            common.resolve_run(str(src), overrides={"gate3.vote.missing": 1})
        except KeyError:
            pass
        else:
            raise AssertionError("unknown override key was accepted")


def test_env_precedence():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = _write_yaml(root, {"project": {"name": "env"}})
        old = os.environ.get("GATE_CONFIG")
        os.environ["GATE_CONFIG"] = str(src)
        try:
            assert common.load_config()["project"]["name"] == "env"
        finally:
            if old is None:
                del os.environ["GATE_CONFIG"]
            else:
                os.environ["GATE_CONFIG"] = old


def test_run_meta_is_explicit_and_atomic():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = _write_yaml(root, {"project": {"name": "meta"}})
        cfg = common.resolve_run(str(src))
        out = root / "run"
        assert not out.exists()
        target = Path(common.write_run_meta(out, cfg, "unit", inputs={"a": 1},
                                            extra={"note": "test"}))
        assert target.exists()
        data = json.loads(target.read_text(encoding="utf-8"))
        assert data["stage"] == "unit"
        assert data["inputs"] == {"a": 1}
        assert data["config"]["project"]["name"] == "meta"
        assert not list(out.glob(".run_meta.*"))


def test_memory_fallback():
    assert common.memory_rss_mb() > 0


def test_vote_import_is_lazy():
    sys.path.insert(0, str(REPO / "pipeline"))
    import gate3_vote
    assert "open3d" not in sys.modules, "gate3_vote imported open3d at module import"
    assert hasattr(gate3_vote, "camera_dirs_to_world")


if __name__ == "__main__":
    test_load_and_resolve()
    test_env_precedence()
    test_run_meta_is_explicit_and_atomic()
    test_memory_fallback()
    test_vote_import_is_lazy()
    print("ALL_PASS")
