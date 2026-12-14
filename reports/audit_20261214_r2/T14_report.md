# T14 — depth/normal inventory (R2, 2026-12-14)

## 结论

| 结论 | 状态 | 依据 |
|---|---|---|
| 深度齐备（local subsets） | PASS for two workspaces | target50 50/50, colmap80 80/80 paired; header 1-channel, same W/H as images |
| 法线齐备 | **FAIL / not sufficient** | normals exist 50/50 and 80/80, but only 10.1% / 8.8% of valid-depth pixels have `|n|>0.9`; 68% are zero vectors |
| 已有融合可复用 | **NOT CLAIMED** | geometric fusion products exist, but the normal coverage is too sparse to claim a geometric re-fusion is supported |
| 全 A 1451 逐图核验 | **BLOCKED** | the 1451 records are on the Windows 5090 `D:\colmap_fullA\dense_2048`; host `lab-5090` is offline (last seen 5 h ago, ssh timeout) |

## Local workspaces (read-only)

Method: `scratch/r2/t14_inventory.py` parses COLMAP's
`<w>&<h>&<c>&` + float32 layout, checks depth 1 channel, normal 3 channels,
same resolution, finite values, valid depth (`>0`), normal length at valid
depth, pair completeness and undistorted image size.  Outputs are
`evidence/T14_<ws>_depth_inventory.csv` and `..._fusion_manifest.json`.

| workspace | depth files | paired | depth valid median | normal `|n|>0.9` median | verdict |
|---|---:|---:|---:|---:|---|
| target50_2048 | 50 | 50 | 19.36% | 10.1% | files PASS; normals sparse |
| colmap80_2048 | 80 | 80 | 12.90% | 8.8% | files PASS; normals sparse |
| cluster_0859_2048 | 47 | 47 | **0.03%** | 0.2% | headers PASS but depth maps are effectively empty; not reusable |

Notes:

- `cluster_0859_2048` reproduces the “declared files exist but data is empty”
  failure mode: header/size checks alone would have marked it available.  The
  usable-fraction check is what flags it.
- Normal maps are written as float32 `2048×1355×3`; zero vectors are common
  where normal estimation failed.  `normal_finite_at_valid=1.0` does not mean
  the normal is usable.
- Depth maps are in the COLMAP model frame.  The 1451 camera centres in
  `colmap80_2048/sparse` differ from `poses_local.json` by an exact rigid
  transform (1.0422° about z, t = 272.078/−248.424/0.004 m, P50 residual
  2.6e-13 m), so a mesh built in the COLMAP frame must declare that transform
  before voting.

## Full A

`reports/audit_20261212/T14/depth_inventory.csv` records 1451 rows, all `ok=1`,
photometric min 0.9566, geometric min 0.2890.  This round could not re-open the
files: `lab-5090` is offline and no copy of `D:\colmap_fullA\dense_2048` exists
on lab.  The full-A row in `status.csv` is therefore BLOCKED, not PASS.

## What is needed to finish T14

1. Bring `lab-5090` online.
2. Run `python scratch/r2/t14_inventory.py --workspace D:\colmap_fullA\dense_2048 --out <run>/T14/fullA`.
3. Require 1451/1451 pairs, depth 1 channel, normal 3 channels, finite, image
   size match; report the `|n|>0.9` fraction.  Do not claim “fusion ready”
   until the normal coverage is stated.
