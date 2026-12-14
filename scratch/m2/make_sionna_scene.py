#!/usr/bin/env python3
"""M2 Step 6 — export the L1 macro7 vote to a Sionna/Mitsuba scene.

Mirrors the audited Gate 4 export (reports/fullA_c2d/scripts/fullA_export.py)
with the macro7 vocabulary: each class becomes one EM submesh with its frozen
default_em_material; water keeps the custom placeholder material (Sionna 2.2
naming pitfall); unknown faces split conservatively into wall_or_high
(concrete proxy) vs low_flat (medium_dry_ground proxy).

Face order is bound to the vote attributes via face_order_sha1; the mesh comes
from the same strict manifest the voter consumed (digest + transform).

Env: VOTE_OUT, SIONNA_OUT, MESH_MANIFEST, REGIONS (A).
Outputs: {SIONNA_OUT}/{tag}_L1_scene.xml, meshes/*.ply,
         {tag}_export_manifest.csv, {tag}_manifest.json
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import building_instances as bi  # noqa: E402  (load_mesh_entry + write_ply)
import vote_ops                 # noqa: E402

OUT = os.environ.get("SIONNA_OUT", "/home/guo/data2/colmap_dense/m2/sionna")
VOTE = os.environ.get("VOTE_OUT", "/home/guo/data2/colmap_dense/m2/vote")
MESH_MANIFEST = os.environ.get(
    "MESH_MANIFEST", "/home/guo/data2/colmap_dense/m2/input/L1_mesh_manifest.json")
REGIONS = [r for r in os.environ.get("REGIONS", "A").split(",") if r]
VOCAB = os.path.join(REPO, "configs", "scene_vocab_macro7.json")
HIGH_M = 2.5
GROUND_CELL = 2.0
GROUND_RADIUS = 25.0
GROUND_PCT = 5.0
# material per class id (macro7 frozen vocabulary default_em_material)
EM_BY_ID = {1: "itu_concrete", 2: "itu_medium_dry_ground", 3: "itu_wood",
            4: "itu_medium_dry_ground", 5: "itu_very_dry_ground",
            6: "itu_water", 7: "itu_metal"}
ITU_TYPE = {"itu_concrete": "concrete", "itu_medium_dry_ground": "medium_dry_ground",
            "itu_very_dry_ground": "very_dry_ground", "itu_wood": "wood",
            "itu_metal": "metal"}


def main():
    vocab = json.load(open(VOCAB, encoding="utf-8"))
    for c in vocab["classes"]:
        assert EM_BY_ID[c["class_id"]] == c["default_em_material"], c["label"]
    os.makedirs(OUT, exist_ok=True)
    for tag in REGIONS:
        V, F, entry, _M = bi.load_mesh_entry(MESH_MANIFEST, tag)
        z = bi.load_attributes(os.path.join(VOTE, f"{tag}_04_mesh_attributes.npz"), F)
        lab = z["label_id"].astype(np.int64)
        evi = z["evidence_type"].astype(np.int64)
        from common import vocab_digest
        vocab_sha = vocab_digest(vocab)
        if str(z["vocab_sha256"][0]) != vocab_sha:
            raise ValueError("vote attributes were built with a different vocab")

        tri = V[F]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(fn, axis=1) / 2.0
        nz = np.abs(fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12))
        fc = tri.mean(axis=1)
        ground = vote_ops.GroundGrid(V, cell=GROUND_CELL, radius=GROUND_RADIUS,
                                     percentile=GROUND_PCT)
        gx = np.clip(((fc[:, 0] - ground.x0) / ground.cell).astype(np.int64),
                     0, ground.nx - 1)
        gy = np.clip(((fc[:, 1] - ground.y0) / ground.cell).astype(np.int64),
                     0, ground.ny - 1)
        zc = ground.grid[gy, gx]
        zf = ground.filled[gy, gx]
        gz = np.where(np.isfinite(zc), zc, zf)
        zrel = np.where(np.isfinite(gz), fc[:, 2] - gz, 0.0)

        key = np.zeros(len(F), dtype=object)
        for cid, em in EM_BY_ID.items():
            key[lab == cid] = em
        is_unk = lab == 0
        unk_high = is_unk & ((nz < 0.5) | (zrel >= HIGH_M))
        unk_low = is_unk & ~unk_high
        key[unk_high] = "unknown_wall_or_high"
        key[unk_low] = "unknown_low_flat"
        assert all(k is not None and k != "" for k in key.tolist())

        # one submesh per EM material (grass+hard_ground share medium_dry_ground)
        names = list(dict.fromkeys(EM_BY_ID.values())) + \
            ["unknown_wall_or_high", "unknown_low_flat"]
        rows = []
        tot_f = tot_a = 0.0
        for name in names:
            m = key == name
            if not m.any():
                continue
            rows.append(dict(submesh=name, itu_type=ITU_TYPE.get(name, ""),
                             faces=int(m.sum()), area_m2=round(float(area[m].sum()), 2),
                             pct_area=round(100 * float(area[m].sum() / area.sum()), 4),
                             observed=int((m & (evi == 1)).sum()),
                             inferred=int((m & (evi == 2)).sum()),
                             unknown_faces=int((m & (evi == 0)).sum())))
            tot_f += int(m.sum())
            tot_a += float(area[m].sum())
        assert tot_f == len(F), (tot_f, len(F))
        assert abs(tot_a - float(area.sum())) < 1.0

        with open(os.path.join(OUT, f"{tag}_export_manifest.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        mdir = os.path.join(OUT, "meshes")
        os.makedirs(mdir, exist_ok=True)
        shapes = []
        ground_z = None
        for name in names:
            m = key == name
            if not m.any():
                continue
            f_idx = F[m]
            uniq, inv = np.unique(f_idx, return_inverse=True)
            vv = V[uniq].astype(np.float32)
            ff = inv.reshape(-1, 3).astype(np.int64)
            if name == "itu_medium_dry_ground" and ground_z is None:
                # median z of road/lawn vertices = site ground reference
                ground_z = round(float(np.median(V[uniq][:, 2].astype(np.float64))), 2)
            p = os.path.join(mdir, f"{tag}_{name}.ply")
            bi.write_ply(p, vv, ff)
            shapes.append((name, os.path.basename(p), len(vv), len(ff)))
            print("wrote", p, len(ff), "faces", flush=True)

        xml = os.path.join(OUT, f"{tag}_L1_scene.xml")
        with open(xml, "w", encoding="utf-8") as f:
            f.write('<scene version="3.0.0">\n')
            for name, fnm, nv, nf in shapes:
                f.write(f"  <!-- {name}: {nf} faces, {nv} vertices -->\n")
                f.write(f'  <shape type="ply" id="sm_{name}">\n')
                f.write(f'    <string name="filename" value="meshes/{fnm}"/>\n')
                if name == "itu_water":
                    f.write('    <bsdf type="radio-material" id="mat-water_placeholder">\n'
                            '      <float name="relative_permittivity" value="78.0"/>\n'
                            '      <float name="conductivity" value="1.0"/>\n'
                            '    </bsdf>\n')
                elif name.startswith("unknown_"):
                    itu = "concrete" if name.endswith("high") else "medium_dry_ground"
                    f.write(f'    <bsdf type="itu-radio-material" id="mat-{name}">'
                            f'<string name="type" value="{itu}"/></bsdf>\n')
                else:
                    f.write(f'    <bsdf type="itu-radio-material" id="mat-{name}">'
                            f'<string name="type" value="{ITU_TYPE[name]}"/></bsdf>\n')
                f.write("  </shape>\n")
            f.write("</scene>\n")
        man = dict(region=tag, mesh_digest=entry["digest"],
                   coordinate_frame="terra_local_metric (poses_local.json)",
                   units="m", up_axis="z", ground_z=ground_z,
                   vocab="macro7-v1", high_m=HIGH_M,
                   unknown_split="|nz|<0.5 or z>=local_ground+2.5 -> wall_or_high; "
                                 "else low_flat",
                   submeshes=rows, totals=dict(faces=tot_f, area_m2=round(tot_a, 2)),
                   scene_xml=os.path.basename(xml))
        json.dump(man, open(os.path.join(OUT, f"{tag}_manifest.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
        print(json.dumps([{k: r[k] for k in ("submesh", "faces", "area_m2", "pct_area")}
                          for r in rows], indent=1))
        print("wrote", xml)


if __name__ == "__main__":
    main()
