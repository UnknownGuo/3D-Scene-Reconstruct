#!/usr/bin/env python3
"""Unified pipeline entry (T04 minimal, phase-1 scope).

Actions:
  validate  — verify a site's frozen lists against its config
  prepare   — create a run directory bound to (site, freeze, config, code)

All rejections are recorded as failures.jsonl entries and exit non-zero.
Sealed A-zone test photos are never opened by this entry; only their paths
are consulted (from frames.csv metadata).
"""
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent
FRAMES = Path.home() / "data2/colmap_dense/m1/frames.csv"
GATE = Path.home() / "data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_config(site: str) -> dict:
    cfgp = PIPE / f"configs/site_{site}.json"
    if not cfgp.exists():
        raise SystemExit(f"unknown site config: {cfgp}")
    cfg = json.loads(cfgp.read_text())
    cfg["_path"] = str(cfgp.relative_to(PIPE))
    cfg["_sha"] = sha256(cfgp)
    return cfg


def sealed_paths() -> set:
    return {r["relative_path"] for r in csv.DictReader(open(FRAMES)) if r["split"] == "test"}


def a_shared_paths() -> set:
    A = {l.strip() for l in open(GATE / "A/image_list.txt") if l.strip()}
    B = {l.strip() for l in open(GATE / "B/image_list.txt") if l.strip()}
    return A.intersection(B)


def code_sha() -> str:
    h = hashlib.sha256()
    for p in sorted((PIPE / "src").glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def validate(site: str, full_digest: bool = True) -> list:
    cfg = load_config(site)
    fails = []
    fp = cfg.get("freeze_path")
    fpath = (PIPE / fp).resolve()
    if not fpath.exists():
        return [{"check": "freeze_exists", "error": str(fpath)}]
    frz = json.loads(fpath.read_text())
    root = Path(os.path.expanduser(cfg["photos_root"]))
    sealed = sealed_paths()
    shared = a_shared_paths() if site == "b_block" else set()
    by_group = {}
    by_cycle = {}
    for p in frz["photos"]:
        by_group.setdefault(p["group"], []).append(p)
        cyc = (p["batch"] if "batch" in p else p["cycle"].split("#")[0], p["cycle"])
        by_cycle.setdefault(cyc, set()).add(p["group"])
        rp = p["rel_path"]
        if rp in sealed:
            fails.append({"check": "sealed_excluded", "photo": rp})
        if rp in shared:
            fails.append({"check": "ab_intersection_excluded", "photo": rp})
        f = root / rp
        if not f.exists():
            fails.append({"check": "file_exists", "photo": rp})
            continue
        if full_digest or (frz["photos"].index(p) % 20 == 0):
            if p.get("sha256") and sha256(f) != p["sha256"]:
                fails.append({"check": "digest", "photo": rp})
        if p.get("group") in ("holdout", "backup"):
            if p.get("dev_check"):
                fails.append({"check": "dev_check_in_holdout", "photo": rp})
            if p.get("dev_seen_thumb"):
                fails.append({"check": "dev_seen_in_holdout", "photo": rp})
            if p.get("trial"):
                fails.append({"check": "trial_in_holdout", "photo": rp})
        elif p.get("sha256") and f.stat().st_size < 1024:
            fails.append({"check": "size", "photo": rp})
    for cyc, groups in by_cycle.items():
        if len(groups) > 1:
            fails.append({"check": "cycle_integrity", "cycle": str(cyc), "groups": sorted(groups)})
    counts = {g: len(v) for g, v in by_group.items()}
    if counts.get("modeling", 0) + counts.get("modeling_dev_check", 0) < 100:
        fails.append({"check": "modeling_min_100", "counts": counts})
    hold = [p for p in frz["photos"] if p["group"] == "holdout"]
    if hold and len(hold) < 10:
        fails.append({"check": "holdout_min_10", "n": len(hold)})
    print(f"[{site}] validate: counts={counts} failures={len(fails)}")
    return fails


def prepare(site: str, run_id: str) -> dict:
    cfg = load_config(site)
    fpath = PIPE / cfg["freeze_path"] if cfg.get("freeze_path") else None
    fsha = sha256(fpath) if fpath and fpath.exists() else None
    rd = PIPE / cfg["output_root"] / run_id
    (rd / "logs").mkdir(parents=True, exist_ok=True)
    man = rd / "manifest.json"
    if man.exists():
        old = json.loads(man.read_text())
        if old.get("freeze_sha") != fsha:
            rec = {"t": time.strftime("%FT%T"), "check": "cache_binding",
                   "error": f"run dir bound to freeze {old.get('freeze_sha')}, refusing different {fsha}"}
            with open(rd / "logs/failures.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            raise SystemExit("cache_binding: " + rec["error"])
        print(f"[{site}] run {run_id} already bound, freeze unchanged — resume allowed")
        return old
    manifest = {"site": site, "run_id": run_id,
                "freeze_sha": fsha, "config": cfg["_path"], "config_sha": cfg["_sha"],
                "entry_code_sha": code_sha(), "started_at": time.strftime("%FT%T%z")}
    man.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"[{site}] prepared run {run_id} -> {rd}")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--action", required=True, choices=["validate", "prepare"])
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--full-digest", dest="full_digest", action="store_true", default=True)
    ap.add_argument("--fast", dest="full_digest", action="store_false")
    a = ap.parse_args()
    if a.action == "validate":
        fails = validate(a.site, a.full_digest)
        if fails:
            outp = PIPE / f"runs/{a.site}/validate_failures.json"
            outp.parent.mkdir(parents=True, exist_ok=True)
            outp.write_text(json.dumps(fails, ensure_ascii=False, indent=1))
            names = sorted({f.get("check", "isolation") for f in fails})
            print(f"VALIDATE FAIL ({len(fails)}) checks={names[:6]} -> {outp}")
            sys.exit(1)
        print("VALIDATE OK")
    else:
        if not a.run_id:
            sys.exit("prepare requires --run-id")
        prepare(a.site, a.run_id)


if __name__ == "__main__":
    main()
