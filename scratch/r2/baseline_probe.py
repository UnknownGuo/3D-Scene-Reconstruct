#!/usr/bin/env python3
"""R2 baseline probe: record exactly which code, environment and inputs this run uses.

Read-only.  Writes one JSON snapshot; never creates run outputs.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys

import numpy as np
import cv2
import yaml


def sha(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def count_lines(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        return sum(1 for _ in f)


def git(*args):
    try:
        return subprocess.check_output(["git", *args], text=True,
                                       stderr=subprocess.STDOUT).strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR: {e}"


def main():
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfg_path = os.environ.get("GATE_CONFIG", os.path.join(repo, "configs", "default.yaml"))
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    paths = cfg.get("paths", {})
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q", "-ra"],
                          cwd=repo, capture_output=True, text=True)
    snap = {
        "generated": np.datetime64("now").astype(str),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "sys_path": sys.path[:5],
        "repo": repo,
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_head": git("rev-parse", "HEAD"),
        "git_status_short": git("status", "--short").splitlines()[:40],
        "git_diff_check": git("diff", "--check").splitlines()[:20],
        "packages": {
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "yaml": yaml.__version__,
        },
        "config": {"path": cfg_path, "sha256": sha(cfg_path)},
        "inputs": {
            "vocab_macro7": {"path": os.path.join(repo, "configs", "scene_vocab_macro7.json"),
                             "sha256": sha(os.path.join(repo, "configs", "scene_vocab_macro7.json"))},
            "vocab_legacy": {"path": paths.get("vocab"), "sha256": sha(paths.get("vocab"))},
            "manifest": {"path": paths.get("manifest"), "sha256": sha(paths.get("manifest")),
                         "lines": count_lines(paths.get("manifest"))},
            "poses_local": {"path": os.path.join(cfg["project"]["stage1_sem"], "gate3", "poses_local.json"),
                            "sha256": sha(os.path.join(cfg["project"]["stage1_sem"], "gate3", "poses_local.json"))},
        },
        "pytest": {
            "returncode": proc.returncode,
            "tail": (proc.stdout + proc.stderr).strip().splitlines()[-6:],
        },
    }
    out = os.environ.get("BASE_OUT")
    text = json.dumps(snap, ensure_ascii=False, indent=2)
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, "w", encoding="utf-8").write(text)
        print("wrote", out)
    print(text)


if __name__ == "__main__":
    main()
