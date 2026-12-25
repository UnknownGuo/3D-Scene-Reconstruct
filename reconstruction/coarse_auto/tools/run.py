"""Build all listed scenes from immutable upstream inputs. No pilot output discovery or cache."""

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from freeze import build, load, sha

ROOT = Path(__file__).resolve().parents[1]
STAGES = "compile unpack prepare screen gable profiles shells breaks pavement vacancy surface grade seat buildings foliage payload pack readback nativeqa".split()
RT = ["radio", "smoke"]


def write(p, x):
    t = p.with_suffix(p.suffix + ".temp")
    t.write_text(json.dumps(x, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False))
    t.replace(p)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def guard_lock(spec):
    check(spec.get("format") == 2 and spec.get("files") and spec.get("scenes"), "unrecognized lock")
    recipe = spec["recipe"]
    check(
        [s["id"] for s in recipe["scenes"]] == [s["id"] for s in spec["scenes"]],
        "scene list mismatch",
    )
    for scene in spec["scenes"]:
        check(
            scene["unit"] == "m" and scene["cell_m"] == 0.5,
            "requires registered metric grid at 0.5 m",
        )
        check(re.fullmatch("[A-Za-z0-9_-]+", scene["id"]), "unsafe output directory name")
        check(
            all(row["role"] == "modeling" for row in scene["frames"]) and scene["frames"],
            "unregistered frame or split",
        )
    for key, digest in spec["files"].items():
        path = Path(key)
        check(
            not path.is_absolute()
            and ".." not in path.parts
            and path.suffix in (".npy", ".npz", ".json", ".bin", ".blend"),
            "unexpected input type or path",
        )
        check(re.fullmatch("[0-9a-f]{64}", digest), "invalid digest")
    for t in recipe["scenes"]:
        for role in ("config", "geometry", "rename", "split"):
            if t.get(role):
                check(Path(t[role]).suffix == ".json", "metadata must be json")
        check(Path(t["cloud"]).suffix == ".npz", "cloud must be npz")


def verify_lock(root, spec):
    guard_lock(spec)
    now = build(root, spec["recipe"])
    if now != spec:
        a, b = now["files"], spec["files"]
        drift = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
        raise ValueError("input drift: " + repr(sorted(drift)[:4]) + " or scene metadata mismatch")


def destination(out, upstream):
    # Never populate official input or project data directories. Any other output must be fresh.
    out = out.expanduser().resolve()
    if out.is_relative_to(upstream):
        check(
            out.is_relative_to(upstream / "pilots"), "write only under pilots or outside upstream"
        )
    check(
        not out.exists() or (out.is_dir() and not any(out.iterdir())),
        "nonempty output; choose a new working directory",
    )
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    return out


def command(stage):
    script = str(ROOT / "auto" / (stage + ".py"))
    if stage == "compile":
        return [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(ROOT / "auto/clip.cpp"),
            "-o",
            "tmp/clip.so",
        ]
    if stage in ("unpack", "pack", "readback"):
        return [
            os.environ["BLENDER"],
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "-t",
            "3",
            "--python-exit-code",
            "11",
            "--python",
            script,
        ]
    if stage == "smoke":
        return [os.environ["SIONNA_PY"], "-u", script]
    return [sys.executable, "-u", script]


def run_scene(scene, out, spec, digest, stages):
    site = scene["id"]
    p = out / site
    p.mkdir()
    tmp = p / "tmp"
    tmp.mkdir()
    logs = p / "logs"
    logs.mkdir()
    cfg = {**scene, "lock_sha256": digest, "files": spec["files"]}
    write(p / "job.json", cfg)
    env = dict(
        os.environ,
        TMPDIR=str(tmp),
        XDG_CACHE_HOME=str(tmp / "cache"),
        MPLCONFIGDIR=str(tmp / "mpl"),
        BLENDER_USER_CONFIG=str(tmp / "blender-config"),
        BLENDER_USER_SCRIPTS=str(tmp / "scripts"),
        PYTHONPATH=str(ROOT / "auto"),
        DRJIT_LIBLLVM_PATH=os.environ.get("DRJIT_LIBLLVM_PATH", ""),
    )
    if not env["DRJIT_LIBLLVM_PATH"]:
        del env["DRJIT_LIBLLVM_PATH"]
    records = {}
    for stage in stages:
        start = time.monotonic()
        cmd = command(stage)
        print(site, stage, "starting", flush=True)
        with (logs / (stage + ".log")).open("x") as log:
            process = subprocess.run(cmd, cwd=p, env=env, stdout=log, stderr=subprocess.STDOUT)
        records[stage] = dict(seconds=round(time.monotonic() - start, 3), exit=process.returncode)
        write(p / "timings.json", records)
        if process.returncode:
            raise RuntimeError(f"{site} failed at {stage}, see {p}/logs/{stage}.log")
    stats = load(p / "plan.json")["numbers"]
    blender = load(p / "blender_check.json")
    result = dict(
        objects=stats,
        native_qa=load(p / "native_qa.json")["summary"],
        model=site + "/model.blend",
        blender=blender,
    )
    if "radio" in stages:
        result.update(rt=site + "/rt/scene.xml", mesh=load(p / "rt/manifest.json")["summary"])
        if "smoke" in stages:
            result["sionna"] = load(p / "rt/load_check.json")
    write(p / "complete.json", result)
    return result


def software():
    return dict(
        python=platform.python_version(),
        packages={
            k: importlib.metadata.version(k)
            for k in ("numpy", "trimesh", "scipy", "shapely", "plyfile")
        },
        compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
    )


def sources():
    paths = (
        list((ROOT / "auto").glob("*.py"))
        + list((ROOT / "auto").glob("*.cpp"))
        + [Path(__file__).resolve(), ROOT / "tools/freeze.py", ROOT / "env.sh", ROOT / "run.sh"]
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path, help="new or empty directory")
    ap.add_argument("--lock", type=Path, default=ROOT / "examples/input.json")
    ap.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    ap.add_argument(
        "--mode",
        choices=("both", "blender", "em"),
        default="both",
        help="em also writes and verifies a native model",
    )
    ap.add_argument(
        "--export-only",
        action="store_true",
        help="write validated XML/PLY without running the optional installed Sionna loader",
    )
    args = ap.parse_args()
    start = time.monotonic()
    base = Path(os.environ["UPSTREAM"]).resolve(strict=True)
    if not args.lock.is_file():
        ap.error("Missing local input lock. Run tools/freeze.py and supply --lock FILE.")
    spec = load(args.lock)
    digest = sha(args.lock)
    guard_lock(spec)
    stages = STAGES.copy()
    if args.mode != "blender":
        stages.extend(RT[:1] if args.export_only else RT)
    for name in ["BLENDER"] + (["SIONNA_PY"] if "smoke" in stages else []):
        check(os.access(os.environ[name], os.X_OK), f"provide executable in {name}")
    check(shutil.which("g++") and __debug__, "g++ and Python checks required")
    out = destination(args.out, base)
    # Exclusive creation protects concurrent starts on the same fresh directory.
    with (out / "RUNNING").open("x") as f:
        f.write(str(os.getpid()))
    try:
        code = sources()
        verify_lock(base, spec)
        check(digest == sha(args.lock), "lock changed while verifying")
        shutil.copyfile(args.lock, out / "input.lock.json")
        info = dict(format=2, lock_sha256=digest, software=software(), sources=code, stages=stages)
        write(out / "build.json", info)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            queue = {
                t["id"]: pool.submit(run_scene, t, out, spec, digest, stages)
                for t in spec["scenes"]
            }
            results = {k: j.result() for k, j in queue.items()}
        verify_lock(base, spec)
        check(
            digest == sha(args.lock) == sha(out / "input.lock.json") and sources() == code,
            "sources or lock changed while building",
        )
        receipt = dict(
            **info,
            upstream_and_code_unchanged=True,
            scenes=results,
            seconds=round(time.monotonic() - start, 3),
        )
        write(out / "COMPLETE.json", receipt)
        print("COMPLETE", out, "seconds", receipt["seconds"], flush=True)
    except BaseException:
        (out / "FAILED.txt").write_text(traceback.format_exc())
        raise
    finally:
        (out / "RUNNING").unlink()


if __name__ == "__main__":
    main()
