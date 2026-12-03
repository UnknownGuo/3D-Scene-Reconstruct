#!/usr/bin/env python3
"""Gate0 冒烟 (a) — 5090 WSL twin：Open3D RaycastingScene + GroundingDINO + SAM2.1 离线加载。

产出（/tmp/smoke_test/）：
  sample_2048.jpg          2048px 样图（由 8K 原图缩放）
  smoke_a_result.json      全部冒烟指标（版本/耗时/显存/失败项如实记录）
  smoke_a.log              运行日志（tmux tee）

判定点：
  1) open3d.t.geometry.RaycastingScene 建立方体 BVH + 射线求交是否可用（补丁1 依赖）；
  2) transformers 离线加载 grounding-dino-base（HF_HOME=/opt/twin/models/hf）推理 1 张 2048px 样图；
  3) `import sam2` 是否缺失（如实汇报）；若缺失，尝试 transformers 原生 Sam2 加载
     /mnt/d/guomingqi/models/sam2.1-hiera-large 补位，并跑一次 mask 预测；
  4) 各阶段峰值显存与耗时。
"""
import json
import os
import sys
import time
import glob
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_meta import collect, module_versions, save  # noqa: E402

OUT = os.environ.get("SMOKE_OUT", "/tmp/smoke_test")
os.makedirs(OUT, exist_ok=True)
RESULT = {}
RES = {}


def phase(name):
    def deco(fn):
        def wrapper(*a, **k):
            t0 = time.time()
            try:
                out = fn(*a, **k)
                RES[name] = {"status": "OK", "seconds": round(time.time() - t0, 2), **(out or {})}
                print(f"[OK] {name}: {round(time.time()-t0,2)}s {out or ''}", flush=True)
            except Exception as e:  # noqa: BLE001
                RES[name] = {"status": "FAIL", "seconds": round(time.time() - t0, 2),
                             "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=6)}
                print(f"[FAIL] {name}: {type(e).__name__}: {e}", flush=True)
            return None
        return wrapper
    return deco


@phase("prepare_sample_image")
def prepare_sample():
    import cv2
    cands = sorted(glob.glob("/home/twin/data/photos/DJI_202607300833_001_溧水/DJI_*_0001.JPG"))
    if not cands:
        cands = sorted(glob.glob("/home/twin/data/photos/DJI_*/DJI_*.JPG"))[:1]
    src = cands[0]
    img = cv2.imread(src)
    h, w = img.shape[:2]
    scale = 2048.0 / max(h, w)
    img2 = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    dst = os.path.join(OUT, "sample_2048.jpg")
    cv2.imwrite(dst, img2)
    return {"src": src, "src_size": [w, h], "out_size": [img2.shape[1], img2.shape[0]], "dst": dst}


@phase("open3d_raycasting")
def o3d_test():
    import open3d as o3d
    import numpy as np
    mesh = o3d.geometry.TriangleMesh.create_box(width=2.0, height=1.0, depth=1.0)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    T = o3d.core.Tensor
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        fov_deg=30.0, center=T([1.0, 0.0, 0.5]), eye=T([0.0, 0.0, 3.0]),
        up=T([0.0, 0.0, 1.0]), width_px=64, height_px=64)
    ans = scene.cast_rays(rays)
    t_hit = ans["t_hit"] if isinstance(ans, dict) else ans.t_hit
    hit_ratio = float((t_hit.float().numpy() < np.inf).mean())
    return {"open3d": o3d.__version__, "hit_ratio": hit_ratio}


@phase("grounding_dino_inference")
def gdino():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    img = Image.open(os.path.join(OUT, "sample_2048.jpg")).convert("RGB")
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base", local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-base", local_files_only=True).to("cuda").eval()
    text = "building . car . tree ."
    inputs = proc(images=img, text=text, return_tensors="pt").to("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        outp = model(**inputs)
    dt = time.time() - t0
    res = proc.post_process_grounded_object_detection(
        outp, input_ids=inputs.input_ids,
        threshold=0.30, text_threshold=0.25)[0]
    n_boxes = int(len(res["scores"]))
    labels = sorted(set(str(l) for l in res["labels"][:12]))
    peak_alloc = int(torch.cuda.max_memory_allocated() / 2**20)
    peak_reserved = int(torch.cuda.max_memory_reserved() / 2**20)
    return {"torch": torch.__version__, "device": torch.cuda.get_device_name(0),
            "boxes": n_boxes, "top_labels": labels, "infer_seconds": round(dt, 2),
            "peak_vram_mib_alloc": peak_alloc, "peak_vram_mib_reserved": peak_reserved,
            "score_top3": [round(float(s), 3) for s in list(res["scores"])[:3]]}


@phase("sam2_package_check")
def sam2_pkg():
    import importlib
    try:
        m = importlib.import_module("sam2")
        return {"installed": True, "path": getattr(m, "__file__", "?")}
    except Exception as e:  # noqa: BLE001
        return {"installed": False, "error": f"{type(e).__name__}: {e}"}


@phase("sam2_transformers_load")
def sam2_hf():
    """sam2 包缺失时，用 transformers 原生 SAM2(sam2_video) 直接加载权重补位。"""
    import torch
    from PIL import Image
    import transformers
    cfg = json.load(open("/mnt/d/guomingqi/models/sam2.1-hiera-large/config.json"))
    arch = cfg.get("architectures", ["?"])[0]
    cls = getattr(transformers, arch, None)
    if cls is None:
        cand = [n for n in ("Sam2Model", "Sam2VideoModel", "Sam2ForMaskGeneration") if hasattr(transformers, n)]
        return {"status": "SKIP", "architectures": arch, "transformers_has": cand}
    model = cls.from_pretrained("/mnt/d/guomingqi/models/sam2.1-hiera-large",
                                local_files_only=True, torch_dtype=torch.float32).to("cuda").eval()
    info = {"architectures": arch, "cls": arch, "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
    # 若有配套 processor，跑一次由 grounding-dino 首个 box 引导的 mask 预测
    try:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained("/mnt/d/guomingqi/models/sam2.1-hiera-large",
                                             local_files_only=True)
        img = Image.open(os.path.join(OUT, "sample_2048.jpg")).convert("RGB")
        # 用上一个阶段记下的 box
        box = RES.get("_gdino_last_box")
        if box is None:
            return {**info, "mask_test": "SKIPPED(no box)"}
        inputs = proc(images=img, input_boxes=[[box]], return_tensors="pt").to("cuda")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.no_grad():
            outp = model(**inputs)
        dt = time.time() - t0
        m = outp.iou_scores.shape
        peak = int(torch.cuda.max_memory_allocated() / 2**20)
        return {**info, "mask_test": "OK", "infer_seconds": round(dt, 2),
                "iou_scores_shape": list(m), "peak_vram_mib_alloc": peak}
    except Exception as e:  # noqa: BLE001
        return {**info, "mask_test": f"FAIL {type(e).__name__}: {e}"}


def main():
    RESULT = collect("smoke_a_twin_gedsam2", extra={"stage": "gate0-smoke-a",
                                                    "purpose": "5090 twin Open3D+GroundedSAM2 offline load"})
    prepare_sample()
    o3d_test()
    # 先跑一次 grounding-dino，把首个 box 存起来供 sam2 用
    try:
        import torch
        from PIL import Image
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        img = Image.open(os.path.join(OUT, "sample_2048.jpg")).convert("RGB")
        proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base", local_files_only=True)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            "IDEA-Research/grounding-dino-base", local_files_only=True).to("cuda").eval()
        inputs = proc(images=img, text="building . car . tree .", return_tensors="pt").to("cuda")
        with torch.no_grad():
            outp = model(**inputs)
        res = proc.post_process_grounded_object_detection(
            outp, input_ids=inputs.input_ids, threshold=0.30, text_threshold=0.25)[0]
        if len(res["boxes"]) > 0:
            RES["_gdino_last_box"] = [round(float(x), 1) for x in res["boxes"][0].tolist()]
        del model, inputs, outp
        torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001
        print(f"[warn] pre-run gdino box extraction failed: {e}", flush=True)
    gdino()
    sam2_pkg()
    sam2_hf()
    RESULT["phases"] = RES
    RESULT["module_versions"] = module_versions(
        ["torch", "torchvision", "transformers", "open3d", "cv2", "numpy", "PIL"])
    RESULT["env"] = {"HF_HOME": os.environ.get("HF_HOME", ""),
                     "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE", "")}
    save(RESULT, os.path.join(OUT, "smoke_a_result.json"))
    n_fail = sum(1 for v in RES.values() if isinstance(v, dict) and v.get("status") == "FAIL")
    print(f"[done] phases={len(RES)} fail={n_fail}", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
