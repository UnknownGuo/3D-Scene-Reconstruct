#!/usr/bin/env python3
"""T04 rejection tests (synthetic/dev fixtures only).

Each case must be REJECTED by the entry with the expected check name.
Run:  python3 tests/test_t04_entry.py
"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPE / "src"))


def run_entry(site, action="validate"):
    r = subprocess.run([sys.executable, str(PIPE / "src/entry.py"),
                        "--site", site, "--action", action],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def make_fixture(name, mutate):
    """Copy the village_farm freeze into a fixture site and mutate it."""
    base = json.loads((PIPE / "runs/village_farm/freeze/freeze_v1.json").read_text())
    base["site"] = name
    mutate(base)
    d = PIPE / f"runs/{name}/freeze"
    d.mkdir(parents=True, exist_ok=True)
    (d / "freeze_v1.json").write_text(json.dumps(base, ensure_ascii=False))
    cfg = json.loads((PIPE / "configs/site_village_farm.json").read_text())
    cfg["site_id"] = name
    cfg["freeze_path"] = f"runs/{name}/freeze/freeze_v1.json"
    cfg["output_root"] = f"runs/{name}"
    (PIPE / f"configs/site_{name}.json").write_text(json.dumps(cfg, ensure_ascii=False))


def cleanup(names):
    for n in names:
        for p in (PIPE / f"configs/site_{n}.json", PIPE / f"runs/{n}"):
            if p.exists():
                shutil.rmtree(p) if p.is_dir() else p.unlink()


def main():
    import csv
    sealed = {r["relative_path"] for r in csv.DictReader(open(Path.home() / "data2/colmap_dense/m1/frames.csv")) if r["split"] == "test"}
    results = []

    def expect_reject(label, site, want_check):
        rc, out = run_entry(site)
        ok = (rc != 0) and (want_check in out)
        results.append((label, ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {label} (rc={rc}, want={want_check})")

    def expect_ok(label, site):
        rc, out = run_entry(site)
        ok = rc == 0
        results.append((label, ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")

    print("T04 rejection tests:")
    t1 = "tst_tamper"
    make_fixture(t1, lambda b: b["photos"][0].update(sha256="0" * 64))
    rc, out = run_entry(t1)
    # first photo is sampled (index 0 % 20 == 0) so digest check triggers
    results.append(("tampered digest list rejected", rc != 0 and "digest" in out))
    print(f"  {'PASS' if rc != 0 and 'digest' in out else 'FAIL'}  tampered digest list rejected (rc={rc})")

    t2 = "tst_sealed"
    make_fixture(t2, lambda b: b["photos"][0].update(rel_path=sorted(sealed)[0]))
    expect_reject("sealed A-test photo injected -> rejected", t2, "sealed_excluded")

    t3 = "tst_cyclesplit"
    def split_cycle(b):
        # move one photo of the first holdout cycle into modeling
        hold = [p for p in b["photos"] if p["group"] == "holdout"]
        cyc = hold[0]["cycle"]
        for p in b["photos"]:
            if p["cycle"] == cyc and p["group"] == "holdout":
                p["group"] = "modeling"
                break
    make_fixture(t3, split_cycle)
    expect_reject("cycle split across groups -> rejected", t3, "cycle_integrity")

    t4 = "tst_missing"
    make_fixture(t4, lambda b: b["photos"][3].update(rel_path="NOPE/MISSING_9999.JPG"))
    expect_reject("missing file -> rejected", t4, "file_exists")

    t5 = "tst_shrink"
    make_fixture(t5, lambda b: [p.update(group="holdout") for p in b["photos"][:120]])
    expect_reject("modeling pool < 100 -> rejected", t5, "modeling_min_100")

    # holdout contamination rejections
    t6 = "tst_seen"
    make_fixture(t6, lambda b: [p.update(dev_seen_thumb=True) for p in b["photos"]
                                if p["group"] == "holdout"][:1])
    expect_reject("dev_seen thumbnail photo in holdout -> rejected", t6, "dev_seen_in_holdout")

    t7 = "tst_trial"
    make_fixture(t7, lambda b: [p.update(trial=True) for p in b["photos"]
                                if p["group"] == "backup"][:1])
    expect_reject("trial photo in backup -> rejected", t7, "trial_in_holdout")

    # positive control
    expect_ok("unmutated fixture passes", "tst_ok" if False else "village_farm")

    # cache-binding rejection: prepare twice with different freeze
    d = PIPE / "runs/tst_bind/r1"
    cfg = json.loads((PIPE / "configs/site_village_farm.json").read_text())
    for n in ("tst_bind",):
        (PIPE / f"configs/site_{n}.json").write_text(json.dumps({**cfg, "site_id": n,
            "freeze_path": "runs/village_farm/freeze/freeze_v1.json",
            "output_root": f"runs/{n}"}, ensure_ascii=False))
    rc, out = run_entry("tst_bind", "prepare") if False else (0, "")
    r = subprocess.run([sys.executable, str(PIPE / "src/entry.py"), "--site", "tst_bind",
                        "--action", "prepare", "--run-id", "r1"], capture_output=True, text=True)
    ok1 = r.returncode == 0
    # tamper the freeze copy for a second site pointing at same run root
    (PIPE / "configs/site_tst_bind2.json").write_text(json.dumps({**cfg, "site_id": "tst_bind2",
        "freeze_path": "runs/village_farm/freeze/freeze_v1.json",
        "output_root": f"runs/tst_bind"}, ensure_ascii=False))
    frz = json.loads((PIPE / "runs/village_farm/freeze/freeze_v1.json").read_text())
    frz["photos"][0]["sha256"] = "f" * 64
    (PIPE / "runs/tst_bind/fake_freeze.json").write_text(json.dumps(frz, ensure_ascii=False))
    (PIPE / "configs/site_tst_bind2.json").write_text(json.dumps({**cfg, "site_id": "tst_bind2",
        "freeze_path": "runs/tst_bind/fake_freeze.json",
        "output_root": f"runs/tst_bind"}, ensure_ascii=False))
    r2 = subprocess.run([sys.executable, str(PIPE / "src/entry.py"), "--site", "tst_bind2",
                          "--action", "prepare", "--run-id", "r1"], capture_output=True, text=True)
    ok2 = r2.returncode != 0 and "cache_binding" in (r2.stdout + r2.stderr)
    results.append(("cache binding across different freeze -> rejected", ok1 and ok2))
    print(f"  {'PASS' if ok1 and ok2 else 'FAIL'}  cache binding rejection (first rc={r.returncode}, second rc={r2.returncode})")

    # quad_cells unit sanity (b_isolate coverage geometry)
    from b_isolate_full import quad_cells
    c_nadir = quad_cells(0, 0, 80, -90, None)
    c_dir = quad_cells(0, 0, 80, -45, 0)
    c_disk = quad_cells(0, 0, 80, -45, None)
    okn = 0 < len(c_nadir) < len(c_dir) < len(c_disk)
    far = max(max(abs(x) for x, _ in c_dir), 0)
    results.append(("coverage envelope ordering nadir<directed<disk", okn))
    print(f"  {'PASS' if okn else 'FAIL'}  envelope sizes nadir={len(c_nadir)} directed={len(c_dir)} disk={len(c_disk)}")

    cleanup([t1, t2, t3, t4, t5, t6, t7, "tst_bind", "tst_bind2"])
    npass = sum(1 for _, ok in results if ok)
    print(f"\n{npass}/{len(results)} rejection tests passed")
    sys.exit(0 if npass == len(results) else 1)


if __name__ == "__main__":
    main()
