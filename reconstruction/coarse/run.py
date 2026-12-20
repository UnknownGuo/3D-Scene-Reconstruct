"""Batch entry point. One verified input bundle -> one isolated, editable area scene.
No SfM, PatchMatch, segmentation inference or publication is launched by this script.
"""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--config", type=Path, required=True, help="Precomputed scene input bundle")
    a.add_argument(
        "--dest",
        type=Path,
        help="New directory for this run. An existing directory will not be overwritten.",
    )
    a.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an existing --dest and reopen the Blender file without touching original modelling inputs.",
    )
    a.add_argument("--threads", type=int, default=3)
    p = a.parse_args()
    conf = p.config.resolve()
    cfg = json.loads(conf.read_text())
    key = cfg["id"]
    if not key or any(not (t.isalnum() or t in "_-") for t in key):
        a.error("Invalid scene identifier")
    if not 1 <= p.threads <= 32:
        a.error("Choose 1-32 CPU threads")
    if p.verify_only and not p.dest:
        a.error("Pass --dest for the existing run")
    directory = (
        p.dest
        or ROOT
        / "runs"
        / (key + "-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
    ).resolve()
    if not p.verify_only:
        directory.mkdir(parents=True, exist_ok=False)
    wk = directory / "work"
    out = directory / "products"
    logs = directory / "logs"
    plates = directory / "figures"
    if p.verify_only:
        if not (wk / key / "pack.json").exists():
            a.error("No verified scene to reopen")
        if (
            hashlib.sha256(conf.read_bytes()).hexdigest()
            != json.loads((wk / key / "evidence.json").read_text())["config"]
        ):
            a.error("Config changed")
    for d in (wk, out, logs, plates):
        d.mkdir(parents=True, exist_ok=True)
    print("run", directory, flush=True)
    env = {
        **os.environ,
        "PYTHONNOUSERSITE": "1",
        "SCENE_CONFIG": str(conf),
        "SCENE_WORK": str(wk),
        "SCENE_OUT": str(out),
        "SCENE_PUBLIC": str(plates),
        "PYTHONPATH": str(ROOT / "src"),
        "COARSE_RASTER": str(wk / "tri.so"),
    }
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
        env[var] = str(p.threads)
    audit_path = directory / ("verify_run.json" if p.verify_only else "run.json")
    rec = {
        "id": key,
        "status": "running",
        "config": str(conf),
        "steps": [],
        "start_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    def write():
        t = audit_path.with_suffix(".part")
        t.write_text(json.dumps(rec, indent=2))
        t.replace(audit_path)

    def run(step, cmd, blender=False):
        e = env.copy()
        if blender:
            e.pop("PYTHONPATH", None)
        begin = time.perf_counter()
        rec["current"] = step
        write()
        log = logs / ("check_" * p.verify_only + step + ".log")
        with log.open("wb") as stream:
            status = subprocess.run(
                cmd, cwd=ROOT, env=e, stdout=stream, stderr=subprocess.STDOUT
            ).returncode
        sec = round(time.perf_counter() - begin, 3)
        rec["steps"].append(dict(step=step, seconds=sec, status=status))
        print(step, "ok" if status == 0 else "failed", sec, flush=True)
        if status:
            print(log.read_text(errors="replace")[-1800:], file=sys.stderr)
            raise RuntimeError(step + " failed; " + str(log))

    def py(step):
        run(step, [sys.executable, "-u", "src/" + step + ".py"])

    blender = [os.environ.get("RECON_BLENDER","blender"), "-b", "--factory-startup", "--disable-autoexec", "-t", str(p.threads)]
    stop = ["--python-exit-code", "1", "--python"]
    try:
        if not p.verify_only:
            run(
                "compile",
                [
                    "g++",
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "src/tri.cpp",
                    "-o",
                    env["COARSE_RASTER"],
                ],
            )
            for k in [
                "prepare",
                "masks",
                "buildings",
                "vegetation",
                "terrain",
                "geo",
                "cars",
                "place",
                "canopies",
                "trees",
                "audit",
                "structure",
                "overview",
            ]:
                py(k)
            run("pack", blender + stop + ["src/pack.py"], True)
        run("reopen", blender + [str(out / key / "scene.blend")] + stop + ["src/reopen.py"], True)
        check = json.loads((wk / key / "reopen.json").read_text())
        summary = json.loads((wk / key / "summary.json").read_text())
        if (check["objects"], check["triangles"]) != (summary["objects"], summary["triangles"]):
            raise ValueError("Model differs from reloaded scene")
        rec["status"] = "verified"
        rec["objects"] = check["objects"]
        rec["sha256"] = check["sha"]
        rec["current"] = None
        print("verified", out / key / "scene.blend", flush=True)
    except BaseException as e:
        rec.update(status="failed", reason=str(e))
        raise
    finally:
        write()


if __name__ == "__main__":
    main()
