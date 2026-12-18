#!/usr/bin/env python3
"""T01: register the read-only A-zone V3 baseline.

Registers paths, versions, sizes and sha256 digests of the V3 deliverables.
Read-only with respect to coarse/; all output goes to
pipeline/runs/t01_baseline/. No recomputation is triggered.
"""
import hashlib, json, time
from pathlib import Path

BASE = Path.home() / "data3/3D-Reconstruction"
V3 = BASE / "coarse/v3"
OUT = BASE / "pipeline/runs/t01_baseline"

FILES = [
    ("object_coarse",  "coarse/v3/report/全A区_第三版_对象粗模.blend"),
    ("terrain_browse", "coarse/v3/report/全A区_第三版_地形浏览.blend"),
    ("terrain_filled", "coarse/v3/closure/report/全A区_第三版_地形补齐.blend"),
    ("product_copy",   "coarse/v3/products/A/scene.blend"),
    ("report_index",   "coarse/v3/report/index.html"),
    ("readme_v3",      "coarse/v3/README.md"),
    ("readme_closure", "coarse/v3/closure/README.md"),
]

LAYERS = {
    "observed_basis": "第二版训练侧几何 + 第三版原地表；关 08 后恢复原地表，09/10 关闭不影响。",
    "layer_07": "原第三版对象粗模内可直接关闭的层（v3 README 第 3 条）。",
    "layer_08": "closure/地形补齐浏览补充层；按 08、07、06 顺序隐藏。",
    "layer_09_fitted": "closure/model、flat09：09 层开启的显示候选，执行原网格范围审计；source=1 插值 / 2 深度约束 / 3 点簇+深度 / 4 墙脚搭接。",
    "layer_10_placeholder": "closure/work、flat10：09+10 均开启的临时浏览副本，含原无网格占位，不允许输入实测验收。",
    "material_warning": "tint.npz 的 class_before 才是类别依据，浏览版材质色不作语义标注。",
}

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reg = {
        "task": "T01",
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "mode": "read-only registration; V3 files untouched; no recomputation triggered",
        "historical_acceptance": "核心区和外围独立验收未通过（coarse/v3/README.md）",
        "layers": LAYERS,
        "missing_incomparable": [],
        "files": [],
    }
    for name, rel in FILES:
        p = BASE / rel
        if not p.exists():
            reg["missing_incomparable"].append(rel)
            continue
        st = p.stat()
        reg["files"].append({
            "name": name, "path": rel, "size": st.st_size,
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime)),
            "sha256": sha256(p),
        })
        print(f"{name:16s} {st.st_size:>12,d} B  sha256={reg['files'][-1]['sha256'][:16]}…")
    (OUT / "register.json").write_text(json.dumps(reg, ensure_ascii=False, indent=1))
    print(f"registered={len(reg['files'])} missing={len(reg['missing_incomparable'])} -> {OUT/'register.json'}")

if __name__ == "__main__":
    main()
