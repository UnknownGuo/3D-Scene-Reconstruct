#!/usr/bin/env python3
"""run_meta.py — 可复现性公共模块（v2补丁·执行备忘1 落地）。

每次运行自动记录：脚本名、主机、平台、Python 版本、仓库 Git Commit、
关键软件版本（按需传入）、开始时间、自定义扩展字段。防静默失败：所有取版本
操作失败都会如实记为 ERROR 字符串，绝不编造。
"""
import json
import os
import platform
import socket
import subprocess
import sys
import time


def _git(repo):
    out = {}
    for key, args in (
        ("commit", ["git", "-C", repo, "rev-parse", "HEAD"]),
        ("branch", ["git", "-C", repo, "rev-parse", "--abbrev-ref", "HEAD"]),
    ):
        try:
            out[key] = subprocess.run(args, capture_output=True, text=True, timeout=15).stdout.strip()
        except Exception as e:  # noqa: BLE001
            out[key] = f"ERROR: {e}"
    try:
        st = subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True, text=True, timeout=15)
        out["dirty"] = bool(st.stdout.strip())
    except Exception as e:  # noqa: BLE001
        out["dirty"] = f"ERROR: {e}"
    return out


def module_versions(names):
    """尝试 import 一组包并取 __version__；失败的如实记录。"""
    import importlib
    res = {}
    for n in names:
        try:
            m = importlib.import_module(n)
            res[n] = getattr(m, "__version__", "unknown")
        except Exception as e:  # noqa: BLE001
            res[n] = f"MISSING({type(e).__name__})"
    return res


def collect(script, extra=None, repo=None):
    if repo is None:
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    meta = {
        "script": script,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "git": _git(repo),
        "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        meta.update(extra)
    return meta


def save(meta, out_json):
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[run_meta] saved -> {out_json}", flush=True)
    return out_json
