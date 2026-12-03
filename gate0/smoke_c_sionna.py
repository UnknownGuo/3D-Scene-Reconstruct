#!/usr/bin/env python3
"""Gate0 冒烟 (c2) — labwire 宿主机：sionna_rt22 venv 在 RTX 3060 上加载 Mitsuba CUDA
variant 并 import sionna.rt，跑一次最小射线求交。
产出：/tmp/smoke_test/smoke_c_sionna_result.json + stdout 日志。
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_meta import collect, module_versions, save  # noqa: E402

OUT = "/tmp/smoke_test"
os.makedirs(OUT, exist_ok=True)
res = {"phases": {}}


def step(name, fn):
    t0 = time.time()
    try:
        res["phases"][name] = {"status": "OK", "seconds": round(time.time() - t0, 2), **(fn() or {})}
        print(f"[OK] {name} {round(time.time()-t0,2)}s {res['phases'][name]}", flush=True)
    except Exception as e:  # noqa: BLE001
        import traceback
        res["phases"][name] = {"status": "FAIL", "seconds": round(time.time() - t0, 2),
                               "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=6)}
        print(f"[FAIL] {name}: {e}", flush=True)


def check_gpu_visible():
    o = os.popen("nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader").read().strip()
    return {"nvidia_smi": o}


def mitsuba_variants():
    import mitsuba
    variants = [v for v in mitsuba.variants() if v.startswith("cuda")]
    mitsuba.set_variant("cuda_ad_mono_polarized")
    import drjit as dr
    return {"variants_cuda": variants, "set": "cuda_ad_mono_polarized",
            "dr_backend": "cuda" if "cuda" in mitsuba.variant() else mitsuba.variant(),
            "dr_version": dr.__version__}


def cuda_ray_intersect():
    import mitsuba as mi
    import drjit as dr
    scene = mi.load_dict({
        "type": "scene",
        "box": {"type": "cube"},
    })
    spp = 8
    ray = mi.Ray3f(o=mi.Point3f(0, 0, 5), d=mi.Vector3f(0, 0, -1))
    si = scene.ray_intersect_preliminary(ray)
    import numpy as _np
    t = float(_np.asarray(si.t).reshape(-1)[0])
    return {"cube_ray_hit_t": t, "spp_ref": spp}


def sionna_rt_import():
    import sionna.rt as srt
    from importlib.metadata import version as _v
    ver = {}
    for pkg in ("sionna-rt", "sionna"):
        try:
            ver[pkg] = _v(pkg)
        except Exception:
            pass
    attrs = [a for a in ("load_scene", "PathSolver", "RadioMaterial", "SceneObject") if hasattr(srt, a)]
    return {"sionna_versions": ver, "sionna.rt_api": attrs}


def main():
    meta = collect("smoke_c_sionna", extra={"stage": "gate0-smoke-c2",
                                            "purpose": "labwire RTX3060 Mitsuba CUDA + sionna.rt load"})
    step("gpu_visible", check_gpu_visible)
    step("mitsuba_cuda", mitsuba_variants)
    step("cuda_ray", cuda_ray_intersect)
    step("sionna_rt", sionna_rt_import)
    meta["phases"] = res["phases"]
    meta["module_versions"] = module_versions(["mitsuba", "drjit", "sionna", "numpy"])
    save(meta, os.path.join(OUT, "smoke_c_sionna_result.json"))
    n_fail = sum(1 for v in res["phases"].values() if v["status"] == "FAIL")
    print(f"[done] fail={n_fail}", flush=True)


if __name__ == "__main__":
    main()
