# Experiment log — R4

Baseline: `393177c` on `audit/t01-r2` (Mac) and new worktree
`/home/guo/data2/worktrees/3D-Scene-Construct_r4` on `audit/t01-r4`.
No running jobs at start (GPU 0%, no tmux, no colmap/gate3 processes).
No SfM, no full-A PatchMatch, no full-A fusion, no 4096.

## E1 — environment / baseline

- `git worktree add ... audit/t01-r4` from the lab repo; HEAD `393177c`.
- `python -m pytest tests/ -q` → **106 passed**, 17.7 s.
- Windows `lab-5090`: ssh timeout; Tailscale `offline, last seen 6 h ago`.

## E2 — T14 local inventory (fixed decoder)

Command (per workspace):

```bash
python scratch/r2/t14_inventory.py \
  --workspace /home/guo/data2/colmap_dense/<ws> \
  --references /home/guo/data2/colmap_dense/<ws>_images.txt \
  --out runs/r4/T14_inventory/<ws>
```

| workspace | exit | paired | empty depth | depth valid median | normal len>0.9 |
|---|---:|---:|---:|---:|---:|
| target50_2048 | 0 | 50/50 | 0 | 0.1936 | 1.000 |
| colmap80_2048 | 0 | 80/80 | 0 | 0.1286 | 1.000 |
| cluster_0859_2048 | 1 | 27/47 | 20 | 0.0025 | 1.000 |

Charts: `T14_inventory/T14_depth_validity.png`, `T14_normals.png`.
Full-A: **BLOCKED** (host offline); no re-run of PatchMatch.

## E3 — g995 trace

- Manifest query: four `*_0995.JPG`; seed is `DJI_20260730085940_0995.JPG`
  index **994**, train, flight 0833_001; index 995 is `..._0996.JPG` val.
- `target_building_selection.csv` row 12 uses the *other* 0995
  (`DJI_20260730091701_0995.JPG`, index 1993).  The name collision is the first
  source of confusion.
- Old point `(-25.8,366.2,-71.2)` = 80-frame mesh centroid (report and
  antigravity review agree).

## E4 — target candidate localization

- Seed 0995: old point projects to (409,816) at 2048; depth at that pixel
  **105.3 m**, old point z **147.5 m**; back-projected visible surface
  `(-11.7,329.6,-50.8)` = south facade of slab `id18`.
- Near-nadir 0729: old point projects onto the blue playground; `id18` is the
  south slab, `id40` the north slab.
- Candidate figure: `T15_target_localization/candidate_buildings.jpg`.
- Status: candidate A (`id18`) chosen; user confirmation pending; no PASS.

## E5 — C1 camera / sparse

`python scratch/r4/c1_id18.py` → 101 views, 12 sectors, distance P50 135 m,
baseline P90 261 m, sparse 11,615 points, reprojection P50/P90/max
1.18/1.97/3.84 px.  Output `C1_camera_sparse.json`.

## E6 — C2 depth on the building

`python scratch/r4/c2_depth_id18.py` → surface-cell coverage as in
`T15_geometry_diagnosis/README.md`.  Key: roof 0% cells with ≥3 views (121
views tested), west 1.9%, north 20.5%, south 40.5%.  Output
`C2_depth_id18.json`.

## E7 — C3/C4 fused cloud and mesh

`python scratch/r4/c3c4_geometry.py` → target50 fused 7,407 points in ROI
(0 roof, 4,315 ground); colmap80 fused 132,467 points (south-biased, 0 north /
0 roof); target50 Poisson 39,577 faces / 1,315 m² / 8 components; fullA mesh
576 faces / 8,096 m², 6.1 m from the cloud.  Output `C3C4_geometry_id18.json`.

## E8 — local 2048 roof-focused experiment

Goal: test whether a set of frames that actually see the roof can recover roof
depth at 2048, before any 4096 proposal.  Inputs: 15 frames where the sparse
roof point projects inside; source model `outA_prior/0` (8192 OPENCV); local
workspace `roof15_2048`; `patch-match.cfg` rewritten with the 15 explicit
sources.

Failures and fixes:

1. First run used `colmap80_2048/sparse` (camera 2048) with 8192 originals →
   `distorted_camera.width == distorted_bitmap.Width() (2048 vs 8192)`.
2. Second run used `colmap80_2048/images` (only 3 of the 15 frames exist there)
   → only 3 views, missing dependencies.
3. Third run used `outA_prior/0` + A_images; `image_undistorter` kept the full
   1451-image model, and auto source selection referenced missing images
   (`Missing image or map dependency ...`).  Fixed by rewriting
   `stereo/patch-match.cfg` with the 15 images and their explicit 14 sources.
4. PatchMatch then processed all 15 views; depth and normal maps were written
   (15 × 11.1 MB depth, 15 × 33.3 MB normal), then fusion and Poisson completed.
5. `C2` on the new workspace (`C2_depth_roof15.json`) and `C3C4_roof15.json`:

| metric | colmap80 baseline | roof15 |
|---|---:|---:|
| roof ≥1-view cell coverage | 18.51% | **40.80%** |
| roof ≥3-view cell coverage | 0.00% | **25.97%** |
| south ≥3-view | 40.46% | 1.23% |
| north ≥3-view | 20.45% | 21.58% |
| fused points in ROI | 132,467 | **246,193** |
| roof-band points | 0 | **69,144** |
| z max | -42.1 | **-25.5** |
| mesh faces / area | — | 490,132 / 7,270.9 m² |
| roof area | — | 684.2 m² |
| components | — | 27 (main 482,938) |
| mesh-to-fused P50/P90 | — | 0.11 / 0.49 m |

Conclusion: 2048 recovers the roof when roof-visible views are used; the
limiter was frame/source selection, not resolution.  The roof15 set loses the
south facade, so a union is required.

No existing workspace or photo was overwritten; output is a new directory.

## E8b — local 2048 roof+south union (25 frames)

Inputs: roof15 + 10 best south-coverage frames from `C2` (`0750, 0709, 0501,
0715, 0497, 0747, 0993, 0744, 0995(085940), 0723`).  Workspace
`roofsouth25_2048`, same source model, explicit 24 sources/view, 2048
PatchMatch + geometric fusion + Poisson.  Runtime ~21 min on the RTX 3060
(25 views, geometric consistency; ~1.5 GB GPU).

Result (`C2_depth_roofsouth25.json`, `C3C4_roofsouth25.json`):

| metric | colmap80 | roof15 | union 25 |
|---|---:|---:|---:|
| roof ≥3-view | 0.00% | 25.97% | **26.08%** |
| south ≥3-view | 40.46% | 1.23% | **39.11%** |
| north ≥3-view | 20.45% | 21.58% | **21.58%** |
| west / east ≥3-view | 1.88 / 13.46% | 0 / 0% | **0.00 / 4.53%** |
| fused points | 132,467 | 246,193 | **380,814** |
| roof-band points | 0 | 69,144 | **69,097** |
| mesh area | — | 7,270.9 m² | **9,131.9 m²** |
| roof mesh area | — | 684.2 m² | **805.0 m²** |
| components | — | 27 | **28 (main 800,917 / 809,928)** |
| mesh-to-fused P50/P90 | — | 0.11 / 0.49 | **0.08 / 0.37 m** |

Conclusion: the union recovers roof + south + north at 2048 (no 4096).  It is
a usable diagnostic carrier for those surfaces; east/west and small satellite
components remain, so L0-C stays NOT_RUN until the target is confirmed and the
east/west gap is addressed.

## E8c — full A inventory on the online 5090

`lab-5090` came online; read-only inspection of `D:\colmap_fullA\dense_2048`
(cmd.exe over OpenSSH; no PatchMatch/fusion started).  Copied the fixed
`t14_inventory.py` (PIL fallback because Windows Python has no cv2), built the
1451-name reference list from `preflight_photos.csv` (sha256 `e32a3b88…`), and
ran:

```bat
python t14_inventory_r4.py --workspace D:\colmap_fullA\dense_2048 ^
  --references D:\colmap_fullA\T14\references1451.txt --out D:\colmap_fullA\T14\r4
```

Result: **1451/1451 paired, 0 empty, 0 failed, all 2048x1355, depth 1ch /
normal 3ch, depth valid min 0.289026 / median 0.946943, normal len>0.9 = 1.0**.
PatchMatch status: start 12:15:35, exit **0** at 22:46:05 (630.5 min), 1451
geometric outputs.  But the log prints `geom_consistency: 0` although the
command requested 1.

Fusion provenance: `fused.ply` mtime **16:58**, while geometric outputs were
written **16:42:40–22:46:03**; `RUN_SUMMARY.md` says the formal fusion was
photometric.  The existing cloud/mesh is therefore not a fusion of the final
geometric set; a new full-A geometric fusion is required but was forbidden
this round.  Full A inventory PASS does not imply fusion readiness.

Further read-only follow-ups:

- **Full-A C2** (`c2_fullA.py`, 1451 maps): roof ≥3-view 65.80%, south 54.41%,
  north 43.29%, west 49.50%, east 50.15%.  The 50/80 subset C2 failure is a
  view-selection failure, not a full-A data failure.
- **Full-A fused ROI** (`fullA_roi_stats.py`): 3,540,491 points in id18 ROI;
  roof band 423,081; south 454,074; north 300,419; west 224,604; east 198,735;
  z max -25.4.
- **Local ROI crop + Poisson** (`fullA_roi_crop.py`, open3d depth 10 on lab):
  3.93M points in, 4.34M faces total / 4.29M in ROI, main component 4.19M,
  roof-top 644.3 m², walls 7,494.0 m², ground 6,401.4 m², distance P50/P90/max
  0.05/0.12/1.43 m; visual review continuous roof/facades.
- The local mesh is **photometric-input**, not a formal geometric fusion; it is
  a diagnostic carrier proving 2048 sufficiency.

## E9 — regression

- `python -m pytest tests/ -q` → **106 passed in 14.57 s**.
- `python -m pytest tests/test_v4.py -q` → **12 passed in 0.24 s**.
- No production code change was required for this round's diagnosis; scratch
  scripts only.
