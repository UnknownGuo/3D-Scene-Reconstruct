#!/usr/bin/env python3
"""Compare A (with smoothing) vs B (no smoothing) for mini-A.

Reads existing A NPZ/PLY and the B NPZ produced by gate3_vote_nosmooth.py.
Writes class/evidence/transition tables and a validation that B + the same
two smoothing rounds reproduces A exactly.
"""
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
sys.path.insert(0, f"{REPO}/pipeline")
from vote_ops import face_adjacency_lean, smooth_edge_aware  # noqa: E402

BASE = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
PILOT = f"{BASE}/pilot_miniA_3d"
OUT = f"{PILOT}/ablation_no_smooth"
A_NPZ = f"{PILOT}/miniA_04_mesh_attributes.npz"
B_NPZ = f"{OUT}/miniA_04_mesh_attributes.npz"
A_PLY = f"{PILOT}/miniA_04_mesh_semantic.ply"
VOCAB = f"{PILOT}/gate/gate2/01_scene_vocab.json"
B_SCRIPT = f"{OUT}/gate3_vote_nosmooth.py"
B_DIFF = f"{OUT}/gate3_vote_nosmooth.diff"

VOCAB_JSON = json.load(open(VOCAB, encoding="utf-8"))
CLASSES = [c["label"] for c in sorted(VOCAB_JSON["classes"], key=lambda c: int(c["class_id"]))]
NAMES = {i + 1: name for i, name in enumerate(CLASSES)}
NAMES[0] = "unknown"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ply_geometry(path):
    raw = open(path, "rb").read()
    idx = raw.find(b"end_header\n") + len(b"end_header\n")
    hdr = raw[:idx].decode("ascii", "ignore")
    nv = int([l for l in hdr.splitlines() if l.startswith("element vertex")][0].split()[-1])
    nf = int([l for l in hdr.splitlines() if l.startswith("element face")][0].split()[-1])
    vt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    ft = np.dtype([("n", "u1"), ("v", "<i4", (3,)), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    V = np.frombuffer(raw, dtype=vt, count=nv, offset=idx)
    F = np.frombuffer(raw, dtype=ft, count=nf, offset=idx + nv * vt.itemsize)["v"].astype(np.int64)
    return np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float64), F


def class_stats(lab, area):
    total = len(lab)
    rows = []
    for cid in range(0, 21):
        m = lab == cid
        n = int(m.sum())
        a = float(area[m].sum())
        rows.append(dict(class_id=cid, class_name=NAMES[cid], faces=n,
                         share=n / total, area_m2=a))
    return rows


def evidence_stats(evi, area):
    total = len(evi)
    rows = []
    for e, name in ((1, "observed"), (2, "inferred"), (0, "unknown")):
        m = evi == e
        rows.append(dict(evidence=name, faces=int(m.sum()), share=float(m.mean()),
                         area_m2=float(area[m].sum())))
    return rows


def main():
    A = np.load(A_NPZ)
    B = np.load(B_NPZ)
    la = A["label_id"].astype(np.int64)
    lb = B["label_id"].astype(np.int64)
    ea = A["evidence_type"].astype(np.int64)
    eb = B["evidence_type"].astype(np.int64)
    ca = A["confidence"].astype(np.float64)
    cb = B["confidence"].astype(np.float64)
    wa = A["weight_best"].astype(np.float64)
    wb = B["weight_best"].astype(np.float64)
    va = A["visible_view_count"].astype(np.int64)
    vb = B["visible_view_count"].astype(np.int64)
    cva = A["class_view_count"].astype(np.int64)
    cvb = B["class_view_count"].astype(np.int64)
    sma = A["smoothed"].astype(np.int64)
    smb = B["smoothed"].astype(np.int64)

    sha_a = str(A["face_order_sha1"][0])
    sha_b = str(B["face_order_sha1"][0])
    assert sha_a == sha_b, (sha_a, sha_b)
    assert len(la) == len(lb) == 850876

    V, F = load_ply_geometry(A_PLY)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(fn, axis=1) / 2.0
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    adj = face_adjacency_lean(F)

    # Validation: B + the same two smoothing rounds should reproduce A.
    lab2, ev2, cf2, sm2, cnt2, flips = smooth_edge_aware(
        lb, B["weight_best"].astype(np.float32), B["evidence_type"].astype(np.uint8),
        B["confidence"].astype(np.float32), adj, fn,
        class_cnt=B["class_view_count"].astype(np.uint16), rounds=2, min_angle_deg=30.0)
    val = dict(
        adj_pairs=int(len(adj)),
        flips=[int(v) for v in flips],
        label_mismatches=int((lab2 != la).sum()),
        evidence_mismatches=int((ev2 != ea).sum()),
        conf_mismatches=int((~np.isclose(cf2, ca, atol=1e-6)).sum()),
        smoothed_mismatches=int((sm2 != sma).sum()),
        class_view_mismatches=int((cnt2 != cva).sum()),
        label_exact=bool(np.array_equal(lab2, la)),
        evidence_exact=bool(np.array_equal(ev2, ea)),
        conf_exact=bool(np.allclose(cf2, ca, atol=1e-6)),
        smoothed_exact=bool(np.array_equal(sm2, sma)),
        class_view_exact=bool(np.array_equal(cnt2, cva)),
    )

    # Class stats
    sa = {r["class_id"]: r for r in class_stats(la, area)}
    sb = {r["class_id"]: r for r in class_stats(lb, area)}
    with open(f"{OUT}/ablation_class_stats.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "B_faces", "B_share", "B_area_m2",
                    "A_faces", "A_share", "A_area_m2",
                    "delta_faces_A_minus_B", "delta_area_m2_A_minus_B"])
        for cid in range(0, 21):
            b, a = sb[cid], sa[cid]
            w.writerow([cid, NAMES[cid], b["faces"], round(b["share"], 6), round(b["area_m2"], 3),
                        a["faces"], round(a["share"], 6), round(a["area_m2"], 3),
                        a["faces"] - b["faces"], round(a["area_m2"] - b["area_m2"], 3)])

    # Evidence stats
    ev_a = {r["evidence"]: r for r in evidence_stats(ea, area)}
    ev_b = {r["evidence"]: r for r in evidence_stats(eb, area)}
    with open(f"{OUT}/ablation_evidence_stats.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["evidence", "B_faces", "B_share", "B_area_m2",
                    "A_faces", "A_share", "A_area_m2",
                    "delta_faces_A_minus_B", "delta_area_m2_A_minus_B"])
        for e in ("observed", "inferred", "unknown"):
            b, a = ev_b[e], ev_a[e]
            w.writerow([e, b["faces"], round(b["share"], 6), round(b["area_m2"], 3),
                        a["faces"], round(a["share"], 6), round(a["area_m2"], 3),
                        a["faces"] - b["faces"], round(a["area_m2"] - b["area_m2"], 3)])

    # Transition matrix B -> A (only final label changes)
    changed = la != lb
    n_changed = int(changed.sum())
    trans = defaultdict(lambda: [0, 0.0])
    for bcls, acls in zip(lb[changed], la[changed]):
        key = (int(bcls), int(acls))
        trans[key][0] += 1
        # area is summed below with a vectorized approach
    for key in list(trans):
        pass
    # vectorized area sum per pair
    pairs = np.stack([lb[changed], la[changed]], 1)
    uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
    pair_faces = np.bincount(inv, minlength=len(uniq))
    pair_area = np.bincount(inv, weights=area[changed], minlength=len(uniq))
    with open(f"{OUT}/ablation_transition_full.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["B_class_id", "B_class_name", "A_class_id", "A_class_name",
                    "changed", "faces", "area_m2", "share_of_changed", "share_of_all"])
        for i, (bcls, acls) in enumerate(uniq):
            n = int(pair_faces[i]); a = float(pair_area[i])
            w.writerow([int(bcls), NAMES[int(bcls)], int(acls), NAMES[int(acls)],
                        int(bcls) != int(acls), n, round(a, 3),
                        round(n / max(n_changed, 1), 6), round(n / len(la), 6)])

    # Key-class flows (outgoing/incoming, excluding identity)
    key_classes = [15, 19, 13, 11, 1, 0]
    key_rows = []
    for kc in key_classes:
        out = [(int(acls), int(pair_faces[i]), float(pair_area[i]))
               for i, (bcls, acls) in enumerate(uniq) if int(bcls) == kc and int(acls) != kc]
        inc = [(int(bcls), int(pair_faces[i]), float(pair_area[i]))
               for i, (bcls, acls) in enumerate(uniq) if int(acls) == kc and int(bcls) != kc]
        out.sort(key=lambda t: -t[1])
        inc.sort(key=lambda t: -t[1])
        for direction, items in (("out", out), ("in", inc)):
            for other, n, a in items[:8]:
                key_rows.append(dict(key_class_id=kc, key_class=NAMES[kc], direction=direction,
                                     other_class_id=other, other_class=NAMES[other],
                                     faces=n, area_m2=round(a, 3),
                                     share_of_key_faces=round(n / max(sa[kc]["faces"], 1), 6)))
    with open(f"{OUT}/ablation_transition_key.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()))
        w.writeheader()
        w.writerows(key_rows)

    # Summary
    gainers = sorted([(cid, sa[cid]["faces"] - sb[cid]["faces"], sa[cid]["area_m2"] - sb[cid]["area_m2"])
                      for cid in range(0, 21)], key=lambda t: -t[1])
    losers = sorted([(cid, sa[cid]["faces"] - sb[cid]["faces"], sa[cid]["area_m2"] - sb[cid]["area_m2"])
                     for cid in range(0, 21)], key=lambda t: t[1])
    summary = dict(
        frames=27, faces=int(len(la)), face_order_sha1=sha_a,
        A_source=A_NPZ, B_source=B_NPZ, A_sha256=sha256(A_NPZ), B_sha256=sha256(B_NPZ),
        B_script=B_SCRIPT, B_script_sha256=sha256(B_SCRIPT),
        B_diff=B_DIFF, B_diff_sha256=sha256(B_DIFF),
        n_changed_final=n_changed,
        n_unchanged_final=int((~changed).sum()),
        n_smoothed_flag_A=int((sma == 1).sum()),
        n_smoothed_flag_B=int((smb == 1).sum()),
        A_smoothing_flips=[207181, 93942],
        A_smoothing_flips_total=301123,
        B_smoothing_flips=[],
        validation=val,
        evidence_A=ev_a, evidence_B=ev_b,
        top_gainers=[dict(class_id=c, class_name=NAMES[c], delta_faces=d, delta_area_m2=round(a, 3))
                     for c, d, a in gainers[:8]],
        top_losers=[dict(class_id=c, class_name=NAMES[c], delta_faces=d, delta_area_m2=round(a, 3))
                    for c, d, a in losers[:8]],
        key_class_net=[dict(class_id=c, class_name=NAMES[c],
                            B_faces=sb[c]["faces"], A_faces=sa[c]["faces"],
                            delta_faces=sa[c]["faces"] - sb[c]["faces"],
                            B_area_m2=round(sb[c]["area_m2"], 3), A_area_m2=round(sa[c]["area_m2"], 3),
                            delta_area_m2=round(sa[c]["area_m2"] - sb[c]["area_m2"], 3))
                       for c in key_classes],
        notes=[
            "A = existing miniA_04 result with two smoothing rounds.",
            "B = same mesh/27 NPZ/poses/vote/normal gate, smoothing rounds disabled.",
            "No 2D detection/segmentation was rerun; no vocab/threshold/area_cap/priority/normal gate/vote weight changed.",
            "Changed-final table counts only faces whose final label differs; faces flipped twice back to B are not in the table but are in smoothed flag.",
            "Smoothing converts unknown to inferred; it does not create observed evidence.",
        ],
    )
    json.dump(summary, open(f"{OUT}/ablation_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(json.dumps(dict(
        changed=n_changed, smoothed_A=int((sma == 1).sum()), smoothed_B=int((smb == 1).sum()),
        validation=val,
        evidence_A=ev_a, evidence_B=ev_b,
        key_net=summary["key_class_net"],
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
