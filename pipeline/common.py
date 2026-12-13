#!/usr/bin/env python3
"""Shared config/IO helpers for the Gate2~3 pipeline.

The module has no import-time side effects: reading YAML is the only work done
at import, and no run directory is created until ``write_run_meta`` is called
explicitly by a command entry point.
"""
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone

try:
    import resource
except ImportError:  # Windows
    resource = None

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(REPO, "configs", "default.yaml")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _deep_set(cfg, dotted, value):
    parts = dotted.split(".")
    cur = cfg
    for key in parts[:-1]:
        if key not in cur or not isinstance(cur[key], dict):
            raise KeyError(f"unknown config key: {dotted}")
        cur = cur[key]
    if parts[-1] not in cur:
        raise KeyError(f"unknown config key: {dotted}")
    cur[parts[-1]] = value


def load_config(path=None):
    """Read a YAML config without touching the filesystem beyond the file."""
    path = path or os.environ.get("GATE_CONFIG", DEFAULT_CONFIG)
    path = os.path.abspath(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping: {path}")
    cfg["_config_path"] = path
    cfg["_config_sha256"] = _sha256_file(path)
    return cfg


def resolve_run(path=None, overrides=None, run_id=None):
    """Resolve a run config with explicit, checked overrides.

    Precedence: explicit ``path`` / ``GATE_CONFIG`` / repo default, then
    ``overrides``.  Unknown dotted keys fail loudly instead of being ignored.
    The function is read-only; callers decide when to persist the snapshot.
    """
    cfg = load_config(path)
    for key, value in (overrides or {}).items():
        _deep_set(cfg, key, value)
    cfg["_run"] = {
        "run_id": run_id or os.environ.get("RUN_ID") or "unset",
        "resolved_at": datetime.now(timezone.utc).isoformat(),
        "config_sha256": cfg["_config_sha256"],
    }
    return cfg


def write_run_meta(out_dir, cfg, stage, inputs=None, extra=None):
    """Atomically write an effective config/input snapshot.

    Returns the absolute path written.  This is the only helper that creates a
    directory; importing ``common`` never writes anything.
    """
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "stage": stage,
        "config_path": cfg.get("_config_path"),
        "config_sha256": cfg.get("_config_sha256"),
        "config": cfg,
        "inputs": inputs or {},
        "extra": extra or {},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    target = os.path.join(out_dir, "run_meta.json")
    fd, tmp = tempfile.mkstemp(prefix=".run_meta.", suffix=".json", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return target


def memory_rss_mb():
    """Return process RSS in MiB, with a portable fallback."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    # ru_maxrss is KiB on Linux, bytes on macOS/BSD.
    if resource is None:
        return 0
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        value //= 1024
    return int(value // 1024)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def load_vocab(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def class_tables(vocab):
    classes = [c["label"] for c in vocab["classes"]]
    ids = [int(c.get("class_id", i + 1)) for i, c in enumerate(vocab["classes"])]
    if ids != list(range(1, len(classes) + 1)):
        raise ValueError(f"class_id must be contiguous 1..N in order; got {ids}")
    cid = {c: i for c, i in zip(classes, ids)}
    prompts = {c["label"]: c["prompt"] for c in vocab["classes"]}
    thresholds = {c["label"]: float(c["threshold"]) for c in vocab["classes"]}
    caps = {c["label"]: float(c["area_cap"]) for c in vocab["classes"]}
    priorities = {c["label"]: int(c["priority"]) for c in vocab["classes"]}
    missing = [k for k in classes if not prompts.get(k)]
    if missing:
        raise ValueError(f"vocab classes missing prompt: {missing}")
    return classes, cid, prompts, thresholds, caps, priorities
