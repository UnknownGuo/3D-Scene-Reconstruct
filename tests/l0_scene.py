#!/usr/bin/env python3
"""L0-A synthetic macro7 scene: two building boxes, ground, five cameras.

Truth is generated with a brute-force Moller-Trumbore ray caster (independent
of Open3D).  Every triangle carries its macro7 class; the production voter must
recover those labels, keep building roofs and walls as ID 1 and keep hard_ground
off vertical faces.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
from common import ClassTable, load_vocab  # noqa: E402

W, H = 100, 75
FX = 120.0
CX, CY = 50.0, 37.5


def _box(x0, x1, y0, y1, z0, z1):
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], np.float64)
    f = np.array([
        [0, 2, 1], [0, 3, 2],      # bottom (down)
        [4, 5, 6], [4, 6, 7],      # top (up)
        [0, 1, 5], [0, 5, 4],      # y0 side
        [2, 3, 7], [2, 7, 6],      # y1 side
        [1, 2, 6], [1, 6, 5],      # x1 side
        [3, 0, 4], [3, 4, 7],      # x0 side
    ], np.int64)
    return v, f


def build_scene(ground_box=(-10, 25, -15, 15)):
    V = []
    F = []
    labels = []
    n = 0

    def add(v, f, lab):
        nonlocal n
        V.append(v)
        F.append(f + n)
        labels.extend([lab] * len(f))
        n += len(v)

    gx0, gx1, gy0, gy1 = ground_box
    vg = np.array([[gx0, gy0, -2], [gx1, gy0, -2], [gx1, gy1, -2], [gx0, gy1, -2]], np.float64)
    fg = np.array([[0, 2, 1], [0, 3, 2]], np.int64)
    add(vg, fg, 2)  # hard_ground
    va, fa = _box(4, 8, -3, 3, -2, 6)
    add(va, fa, 1)  # building A
    vb, fb = _box(12, 16, -3, 3, -2, 4)
    add(vb, fb, 1)  # building B
    return np.vstack(V), np.vstack(F), np.array(labels, np.uint8)


def look_at(C, target, up=np.array([0.0, 0.0, 1.0])):
    C = np.asarray(C, np.float64)
    z = np.asarray(target, np.float64) - C
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)  # world -> camera rows
    return R, -R @ C


def cast(V, F, C, R, u, v):
    """Return per-pixel face id (nearest positive hit) or -1."""
    d_cam = np.stack([(u - CX) / FX, (v - CY) / FX, np.ones_like(u)], axis=-1)
    d = d_cam @ R
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    best_t = np.full(u.shape, np.inf)
    best_f = np.full(u.shape, -1, np.int64)
    v0 = V[F[:, 0]]
    e1 = V[F[:, 1]] - v0
    e2 = V[F[:, 2]] - v0
    for fi in range(len(F)):
        p = np.cross(d, e2[fi])
        det = np.einsum("...i,i->...", p, e1[fi])
        ok = np.abs(det) > 1e-12
        inv = np.zeros_like(det)
        inv[ok] = 1.0 / det[ok]
        tv = C - v0[fi]
        uu = np.einsum("...i,i->...", p, tv) * inv
        q = np.cross(tv, e1[fi])
        vv = np.einsum("...i,i->...", d, q) * inv
        t = np.einsum("i,i->", e2[fi], q) * inv
        hit = ok & (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (t > 1e-6) & (t < best_t)
        best_t[hit] = t[hit]
        best_f[hit] = fi
    return best_f


def write_scene(root, n_frames=5, frame_ids=None, split="train", region="miniA",
                include_val_npz=False, ground_box=(-10, 25, -15, 15)):
    root = Path(root)
    for d in ("gate/gate2", "gate/gate3", "seg/" + region, "out", "terra/MINIA"):
        (root / d).mkdir(parents=True, exist_ok=True)
    V, F, face_label = build_scene(ground_box)
    # OBJ for the legacy loader path (not used by strict manifest mode).
    obj = root / "terra" / "MINIA" / "MINIA.obj"
    with obj.open("w") as f:
        for x, y, z in V:
            f.write(f"v {x:.4f} {y:.4f} {z:.4f}\n")
        for a, b, c in F:
            f.write(f"f {a+1} {b+1} {c+1}\n")
    ply = root / "terra" / "MINIA" / "MINIA.ply"
    import struct
    with ply.open("wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(V)}\n".encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(F)}\n".encode())
        f.write(b"property list uchar int vertex_indices\nend_header\n")
        f.write(np.asarray(V, np.float32).tobytes())
        for a, b, c in F:
            f.write(struct.pack("<B3i", 3, int(a), int(b), int(c)))
    (root / "gate" / "gate3" / "need_blocks.txt").write_text("miniA MINIA\n")
    vocab = load_vocab(REPO / "configs" / "scene_vocab_macro7.json")
    table = ClassTable(vocab)
    cams = [
        ("c0", np.array([6.0, -22.0, 14.0])),
        ("c1", np.array([6.0, 22.0, 14.0])),
        ("c2", np.array([-6.0, 0.0, 18.0])),
        ("c3", np.array([20.0, 8.0, 12.0])),
        ("c4", np.array([14.0, -18.0, 10.0])),
    ][:n_frames]
    frames = []
    poses = {region: {"K": [FX, FX, CX, CY, 0, 0, 0, 0], "wh": [W, H], "D": None,
                      "frames": {}}}
    ys = np.arange(H) + 0.5
    xs = np.arange(W) + 0.5
    uu, vv = np.meshgrid(xs, ys)
    for idx, (name, C) in enumerate(cams):
        target = np.array([8.0, 0.0, 2.0]) if idx < 3 else np.array([10.0, 0.0, 1.0])
        R, t = look_at(C, target)
        fi = cast(V, F, C, R, uu, vv)
        lm = np.zeros((H, W), np.uint8)
        m = fi >= 0
        lm[m] = face_label[fi[m]]
        cf = m.astype(np.float32)
        gi = (frame_ids[idx] if frame_ids else 100 + idx)
        import hashlib
        photo = root / f"{name}.jpg"
        photo.write_bytes(name.encode())
        np.savez_compressed(root / "seg" / region / f"seg_{gi}.npz",
                            global_index=gi, image=photo.name, config_sha256="fixture",
                            source_sha256=hashlib.sha256(photo.read_bytes()).hexdigest(),
                            label_map=lm, conf_map=cf, score_map=cf,
                            classes=np.array(table.classes),
                            vocab_sha256=np.array([table.digest]))
        seal_frame(root / "seg" / region / f"seg_{gi}.npz")
        poses[region]["frames"][f"{name}.jpg"] = {
            "R_wc": R.tolist(), "C": C.tolist(), "global_index": gi, "split": split}
        frames.append({"global_index": gi, "filename": f"{name}.jpg", "flight": "",
                       "split": split, "region": region})
    if include_val_npz:
        gi = (frame_ids[-1] if frame_ids else 999) + 50
        np.savez_compressed(root / "seg" / region / f"seg_{gi}.npz",
                            label_map=np.zeros((H, W), np.uint8),
                            conf_map=np.zeros((H, W), np.float32),
                            score_map=np.zeros((H, W), np.float32),
                            classes=np.array(table.classes),
                            vocab_sha256=np.array([table.digest]))
    with (root / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["global_index", "filename", "flight",
                                          "split", "region"])
        w.writeheader(); w.writerows(frames)
    (root / "gate" / "gate3" / "poses_local.json").write_text(json.dumps(poses))
    manifest = {"meshes": {region: {
        "path": str(ply), "digest": None,
        "coordinate_frame": "synthetic-local-metric", "units": "m", "up_axis": "z",
        "transform": {"type": "identity"},
        "checkpoints": [{"mesh": [6.0, 0.0, 6.0], "model": [6.0, 0.0, 6.0]}]}}}
    return root, manifest, table, face_label, V, F, poses


def seal_frame(p):
    import hashlib
    with np.load(p) as z:
        meta = {k: z[k].item() for k in ("global_index", "image", "source_sha256",
                                         "config_sha256", "vocab_sha256")}
        meta["label_wh"] = list(z["label_map"].shape[::-1])
    j = p.with_suffix(".json")
    j.write_text(json.dumps(meta))
    p.with_suffix(".done.json").write_text(json.dumps(dict(
        meta, status="complete", npz_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        json_sha256=hashlib.sha256(j.read_bytes()).hexdigest())))


def mesh_digest_for_obj(obj_path):
    """Digest exactly as mesh_io.load_mesh will compute it."""
    sys.path.insert(0, str(REPO / "pipeline"))
    import mesh_io
    return mesh_io.mesh_digest(mesh_io.load_mesh(str(obj_path)))


def run_vote(root, manifest, region="miniA", extra_env=None):
    root = Path(root)
    mp = root / "mesh_manifest.json"
    for entry in manifest["meshes"].values():
        entry["digest"] = mesh_digest_for_obj(entry["path"])
    mp.write_text(json.dumps(manifest))
    cfg = {
        "project": {"stage1_sem": str(root / "gate"), "terra_dir": str(root / "terra"),
                    "gate1_dir": str(root / "gate1")},
        "paths": {"pilot_seg": str(root / "seg"), "pilot_vote": str(root / "out"),
                  "vocab": str(root / "gate" / "gate2" / "01_scene_vocab.json"),
                  "vocab_macro7": str(REPO / "configs" / "scene_vocab_macro7.json")},
        "gate2": {"macro7": {
            "expected_classes": ["building", "hard_ground", "woody_vegetation",
                                 "grass", "bare_soil", "water", "vehicle"],
            "class_ids": [1, 2, 3, 4, 5, 6, 7]}},
        "gate3": {"vote": {
            "vocab_profile": "macro7",
            "vocab": str(REPO / "configs" / "scene_vocab_macro7.json"),
            "frames_selected": str(root / "frames.csv"),
            "mesh_manifest": str(mp),
            "require_mesh_frame": True, "min_mesh_inframe_fraction": 0.01,
            "d0": 80.0, "local_ground_radius": 15.0, "local_ground_percentile": 5.0,
            "ground_grid_cell": 2.0, "smoothing_min_angle_deg": 30.0,
            "horizontal_classes": ["hard_ground", "grass", "bare_soil", "water"],
            "vertical_classes": [],
            "legacy_horizontal_classes": [], "legacy_vertical_classes": [],
            "horizontal_abs_nz_gt": 0.5, "vertical_abs_nz_lt": 0.5,
            "observed_min_views": 3, "observed_min_class_views": 2,
            "hole_margin": 20.0, "hole_vox": 0.5, "hole_min_frames": 2,
            "hole_max_per_frame": 500}},
    }
    (root / "config.yaml").write_text(json.dumps(cfg))
    env = os.environ.copy()
    env.update({
        "PHOTO_ROOT": str(root),
        "GATE_CONFIG": str(root / "config.yaml"),
        "GATE_DIR": str(root / "gate"),
        "TERRA_DIR": str(root / "terra"),
        "SEG_OUT": str(root / "seg"),
        "VOTE_OUT": str(root / "out"),
        "VOTE_REGIONS": region,
        "VOTE_VOCAB_PROFILE": "macro7",
        "VOTE_VOCAB": str(REPO / "configs" / "scene_vocab_macro7.json"),
        "PYTHONPATH": str(REPO / "pipeline") + os.pathsep + env.get("PYTHONPATH", ""),
    })
    env.update(extra_env or {})
    return subprocess.run([sys.executable, str(REPO / "pipeline" / "gate3_vote.py")],
                          cwd=str(root), env=env, capture_output=True, text=True)
