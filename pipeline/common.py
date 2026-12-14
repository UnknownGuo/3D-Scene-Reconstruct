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
import numpy as np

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


def vocab_digest(vocab):
    """Content digest of the class table (order and values included)."""
    payload = json.dumps(vocab, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class ClassTable:
    """One class table shared by segmentation, voting, export and palettes.

    ``classes`` keeps declaration order; lookups always go through ``id2label``
    so a table with a gap (e.g. water ID 6 disabled) cannot shift labels.
    ``n_slots`` is ``max(class_id) + 1`` and includes the reserved 0/unknown.
    """

    def __init__(self, vocab):
        self.vocab = vocab
        self.raw = vocab["classes"]
        self.classes = [c["label"] for c in self.raw]
        self.ids = [int(c.get("class_id", i + 1)) for i, c in enumerate(self.raw)]
        self.n_slots = max(self.ids) + 1 if self.ids else 1
        self.cid = {c: i for c, i in zip(self.classes, self.ids)}
        self.id2label = {i: c for c, i in zip(self.classes, self.ids)}
        self.prompts = {c["label"]: c.get("prompt", "") for c in self.raw}
        self.thresholds = {c["label"]: float(c.get("threshold", 0.5)) for c in self.raw}
        self.caps = {c["label"]: float(c.get("area_cap", 1.0)) for c in self.raw}
        self.priorities = {c["label"]: int(c.get("priority", 0)) for c in self.raw}
        self.enabled = {c["label"]: bool(c.get("enabled", True)) for c in self.raw}
        self.rgb = {c["label"]: tuple(int(v) for v in c["rgb"]) for c in self.raw
                    if "rgb" in c}
        self.digest = vocab_digest(vocab)
        self.version = str(vocab.get("vocab_metadata", {}).get("version", ""))

    def validate(self, require_contiguous=False, require_rgb=False, require_prompt=True):
        problems = []
        if self.ids != sorted(self.ids):
            problems.append(f"class_id must be ascending: {self.ids}")
        if len(set(self.ids)) != len(self.ids):
            problems.append(f"duplicate class_id: {self.ids}")
        if self.ids and self.ids[0] < 1:
            problems.append(f"class_id 0 is reserved for unknown: {self.ids}")
        if require_contiguous and self.ids != list(range(1, len(self.ids) + 1)):
            problems.append(f"class_id must be contiguous 1..N: {self.ids}")
        if require_prompt:
            missing = [c for c in self.classes if not self.prompts.get(c)]
            if missing:
                problems.append(f"classes missing prompt: {missing}")
        if require_rgb:
            missing_rgb = [c for c in self.classes if c not in self.rgb]
            if missing_rgb:
                problems.append(f"classes missing rgb: {missing_rgb}")
            for c, rgb in self.rgb.items():
                if len(rgb) != 3 or any(v < 0 or v > 255 for v in rgb):
                    problems.append(f"{c}: invalid rgb {rgb}")
        return problems

    def palette(self, unknown=(0, 0, 0)):
        """(n_slots, 3) uint8 palette indexed by class ID."""
        pal = np.zeros((self.n_slots, 3), np.uint8)
        pal[0] = unknown
        for label, cid in self.cid.items():
            if label in self.rgb:
                pal[cid] = self.rgb[label]
        return pal

    def labels_for_ids(self, ids):
        out = []
        for i in np.asarray(ids).reshape(-1):
            out.append(self.id2label.get(int(i), f"unknown_id_{int(i)}"))
        return out


def class_table(vocab):
    return ClassTable(vocab)


def class_tables(vocab):
    """Backward-compatible 6-tuple; full table via :func:`class_table`."""
    t = ClassTable(vocab)
    problems = t.validate(require_prompt=False)
    if problems:
        raise ValueError("; ".join(problems))
    return t.classes, t.cid, t.prompts, t.thresholds, t.caps, t.priorities
