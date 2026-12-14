# R5-A experiment log

Baseline `7dec428`; Linux `_r5` worktree at `393177c` (pipeline same; docs only ahead). Windows `lab-5090` read-only. No SfM/PatchMatch/fusion/Poisson/formal L0-C.

## A1 — photos

- `a1_view_search.py`: projected A/B/playground centres for all 1451 images; found 0713/0745/0040/0330/0995.
- `a1_annotate.py`: full-frame 2048×1355, no resize/crop; A red/B blue/playground green; N arrow; 0995 A south facade 4/4 corners; 0330 roof arrow; 2× crops.
- Old 3-panel figure failure reproduced: 2048 camera width applied to 8192 original, each panel 900×2399 (aspect 0.375), while actual projection assumed 900×~595. Discarded.
- Visual check 0713: A left, B right, playground green ring, aspect normal.

## A2 — coordinates

- `a2_transform.py`: 1451 pairs; first merge of region A/B gave 214 duplicate basenames and 0.2 m outliers; fixed by using only region A. Fit R/t = chain exactly; residuals 0; regression point 0.000366 m.
- `a2_depth_windows.py`: 11×11 on 0995; north 127.03→108.56, playground 173.50→123.96, old 147.51→105.42; south 113.21→116.92 visible.
- `a2_reprojection.py`: parsed points3D tracks; 2 m ROI = 11,578 points / 53,428 obs; per-obs 0.290/0.624 px; per-point 0.294/0.493; point field 1.227/2.027.

## A3 — meshes

- `a3_bad_meshes.py`: raw PLY parse; roof15 6 NaN, 60 unique associated faces; roofsouth25 3/36; target 3 degenerate, 494 nonmanifold; `load_mesh` rejects all.
- `a3_details.py`: bad-region plots; target 493/494 nonmanifold midpoints inside 5 m pad; degenerate areas 0.
- `a3_nonmanifold_plot.py`: target nonmanifold map.
- Codex table’s 20/12 faces differs from raw 60/36; likely dedup/aggregation; vertex indices and neighborhoods agree. No repair/rebuild.

## A4 — metrics

- `a4_metrics.py`: fullA 576 faces vs 3,540,491 points → 0.392/1.065/3.145 m, 8 faces >2 m; union bands 370.91/72.39/361.74=805.04; area sample seed 851 100k → 0.105/0.864; fullA Poisson main 4,235,195/4,336,087=97.67% (1,093 comps after cleanup).
- `a4_c2_full.py` on Windows: all 1451 views; facing/in_frame/valid_3m/grazing; 1/2/3 m sensitivity; per-cell CSVs; roof in_frame 58, valid3 46, ge3 65.8% at 3 m (27.4% at 1 m, 49.0% at 2 m). 3 m is diagnostic only.
- Missing-surface rate NOT_RUN (no independent reference).

## A5 — T14 provenance

- `a5_photo_decode.py`: 1451/1451 actual PIL `load()`, 8192×5460, 0 fail; truncated sample size passes but load fails.
- `a5_log_summary.py`: two passes, 0:1451 and 1:1451; photometric 12:15–16:43, geometric 16:42–22:46; 1451 photometric + 1451 geometric writes; 0 errors.
- Fusion 16:45–16:58 vs geometric end 22:46; summary says photometric; existing fused not final geometric.
- `checked_run.sh`: successful step + stale 20 + missing 127 + upstream 7; first version hit unbound `$tmp` in EXIT trap, fixed; final `ALL NEGATIVE TESTS PASS`.

## Regression

- `pytest tests/ -q`: 106 passed in 17.65 s.
- `pytest tests/test_v4.py -q`: 12 passed in 0.21 s.
- No production code/threshold change.

## Resources

- Windows 5090: 127.3 GB RAM, RTX 5090 32 GB, D: 404 GB free; fullA workspace 141.9 GB.
- Linux: RTX 3060 12 GB; no new GPU job except existing data reads; A3/A4 CPU; A4 C2 on Windows CPU.
- No original photo/model/depth overwritten; new outputs under `runs/r5` and `reports/audit_20261214_r5`.
