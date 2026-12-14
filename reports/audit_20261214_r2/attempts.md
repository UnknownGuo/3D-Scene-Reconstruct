# R2 attempts and failure record (2026-12-14)

Machine: lab (RTX 3060, Linux), worktree `/home/guo/data2/worktrees/3D-Scene-Construct_r2`,
branch `audit/t01-r2` from `c29302f2b9d79be28b4bb7cc8ac16bf9271c042c`.
Interpreter: `/home/guo/data/rt_venvs/gt_seg/bin/python` (3.12.3, numpy 2.5.4,
open3d 0.20.0, opencv 5.1.0, torch 2.5.1+cu121).
Source of truth for code/commits: Mac worktree
`/Users/unknown_guo/Documents/南航读博/19.code/3D-Scene-Reconstruct-audit`;
lab is the execution copy (rsync, no commits).

## Baseline (before fixes)

- `python -m pytest tests/ -q -ra` → **52 passed**. The old suite passed even
  though R01–R13 defects existed; this is the reason the new regression set was
  written first (RED) and the old green suite is not accepted as evidence.
- Frozen inputs: config sha `e7d2b203…`, macro7 vocab sha `4cb89dff…`,
  manifest sha `1a289cea…` (4414 data lines), poses sha `b995eeef…`.
- Frozen frame table `reports/audit_20261214_r2/frozen/frames.csv`:
  1451 rows, 1175 train / 136 val / 140 test; `global_index 994` =
  `DJI_20260730085940_0995.JPG` train; `995` = `DJI_20260730085941_0996.JPG` val;
  1451 unique filenames.

## R1 — vocabulary split (R01)

- Reproduced: `gate3_vote` read `{GATE}/gate2/01_scene_vocab.json` and built IDs
  by list position; a macro7 NPZ would label building as legacy facade and
  hard_ground as glass. `vocab_validate --expected` defaulted to the candidate
  file itself.
- Fix: one `ClassTable` (ID/name/prompt/threshold/cap/priority/rgb/enabled/digest);
  vote/segment/export/palette all use `id2label`; NPZ must carry `classes` +
  `vocab_sha256`; validator defaults to `configs/default.yaml` and refuses
  self-validation.
- Evidence: `tests/test_r01_vocab_e2e.py` (generic gap/22-class tables,
  production rejection, self-validation, macro7 two-building scene with PLY
  colour readback) and `tests/test_vocab.py`.

## R2 — pose–mesh registration (R02)

- Attempt 1: run the real 5-frame macro7 sample on the miniA Terra mesh
  (`pilot_miniA_3d/terra/MINIA/MINIA.obj`, 850,834 faces after removing 42
  degenerate faces). Vote exit 0 but only 395 pixel hits / 31 faces;
  `observed=0.0, unknown=1.0`.
- Diagnosis: project mesh vertices with `R_wc` → **0.0%** in frame; `R_wc.T` →
  **100%** (diagnostic only). The 5 selected frames look away from the miniA
  crop under the correct convention. This reproduces the historical
  `pose_mesh: BLOCKED` note in `c01_fix_20261212/c01_run_info.json`.
- Action: the production entry now refuses this case:
  `pose-mesh registration mismatch: only 0.00% ... R_wc.T would give 100.00%;
  a transpose is not accepted as a fix without an independent control point
  check.` Exit 1, `vote_failure.json` written. L0-C on miniA is BLOCKED.
- Independent data: the COLMAP model (`colmap80_2048/sparse`, 1451 images) and
  `poses_local.json` camera centres differ by an exact rigid transform:
  R = 1.0422° about z, t = (272.078, −248.424, 0.004) m, residual
  P50/P90/max = 2.6e-13/2.8e-13/3.4e-13 m over 1451 cameras. The transform is
  fitted, not independently measured, so R02 remains UNVERIFIED.
- Real target50 mesh with that transform: mesh-in-frame median 72.6% (min
  65.7%), checkpoint residuals 0.000 m (identity by construction), vote exit 0.

## R3 — frozen frame identity (R03)

- New gates: every NPZ must map to one planned train row; missing pose, missing
  planned NPZ, extra/cross-split NPZ, duplicate `global_index`, frame/pose name
  mismatch all exit non-zero. Evidence: `tests/test_r03_r04_gates.py`.
- Real table recomputed read-only, see baseline above.

## R4 — empty success (R04)

- Reproduced: a zero-label 5-frame scene previously exited 0 with all-unknown.
  Now `no positive-weight vote` → exit 1. Invalid label 99, NaN confidence,
  wrong vocab sha, cross-split NPZ all exit 1 with the reason in
  `vote_failure.json`. Normal scene records
  planned=5/matched=5/read=5/valid=5 and asserts class≤valid≤visible.

## R5 — camera models (R05)

- Reproduced: RADIAL `(1000,320,240,-0.05,0.01)` was read as `fx,fy,cx,cy` and
  produced K = [[1000,0,240],[0,320,−0.05]]; k2 was dropped.
- Fix: single-focal radial models; Brown/FULL_OPENCV/fisheye/FOV forward and
  inverse distortion; THIN_PRISM and RAD_TAN explicitly refused.
- Evidence: `tests/test_r05_camera_models.py` (independent formula at 1e-9,
  round trips 1e-7/1e-8).

## R6 — PLY parsing (R06)

- Reproduced: binary face parsing consumed only the index list; a pipeline PLY
  with face RGB would desynchronise the stream. ASCII accepted a declared
  4-index face with 3 indices; NaN vertices passed the degeneracy check.
- Fix: consume/skip every declared property, read face RGB, require
  supplied==declared and n==3, reject non-finite vertices, digest includes face
  colours. Evidence: `tests/test_r06_mesh_ply.py`.

## R7/R8 — hole rays and local ground (R07/R08)

- Reproduced: `dirs_flat[fi]` used the filtered-array position `j`, not the
  original pixel `midx[j]`; ground was a global 1st percentile.
- Fix: store/use `pixel`; `GroundGrid` (2 m cell, 15 m radius, 5th percentile,
  gap fill) in the production entry; two-to-three-step ray-to-ground solve;
  reason counters. Evidence: `tests/test_r07_hole_rays.py` (P=C+t·d residual
  <0.05 m, t>0, pixel in original indices).

## R9 — smoothing weight (R09)

- Reproduced: a relabelled face reused its direct `w_best` in round 2.
- Fix: `cur_w` starts at direct weight, becomes propagation weight after a
  flip; snapshots per round. The 10–9–8 chain no longer converts the weight-8
  face through the stale weight 9; 10–1–2 cannot be flipped back by weight 2.
  Evidence: `tests/test_r09_smoothing_weights.py`.

## R10/R11/R13 — resume, coverage, memory

- R10 unit contract implemented and tested; real clean/resume byte parity not
  run (UNVERIFIED).
- R11 direction rule implemented (10° + 3 m baseline); synthetic in-place
  rotation test returns 2 directions, not 7. Real 1451 coverage not rerun
  (UNVERIFIED).
- R13 compact aggregation exact vs full; target50 run peak RSS 265 MB / 3.1 s
  for 419k faces × 5 frames; representative-block budget not measured.

## T13 L0

- L0-A: synthetic macro7 scene passes (labels, counts, colours, run record).
- L0-B: all negative injections exit non-zero with the expected stage.
- L0-C: real target50 sample executed: 419,238 faces, 5 frames, 1.21M hits,
  18,995 observed faces (4.53%), 66,576 inferred, 333,667 unknown. The target
  point is on the blue playground; roofs are under-covered (879 observed roof
  faces vs 13,465 wall faces). L0-C category/roof agreement **FAIL**.
- L0-D: historical 30+4 regression not run (UNVERIFIED).

## T14

- Local subsets: target50_2048 50/50 paired, depth valid median 19.4%, normals
  length>0.9 at 10.1% of valid pixels; colmap80_2048 80/80, 12.9%, 8.8%;
  cluster_0859_2048 47/47 headers but median depth valid 0.0003 (empty maps).
- Full A 1451 files are on the offline Windows 5090 (`D:\colmap_fullA`); host
  last seen 5 h ago, no route. Full-A per-image normals **BLOCKED**.

## T15

- Target projects to the blue playground in 11/12 target50 frames (z 71–128 m,
  camera-frame). Depth at the projected pixel is 36–52 m behind the target
  (median |diff| 43.45 m); nearest mesh surface is 22.11 m away. The old 70 m
  window is therefore centred on a void above the playground, not on a building
  surface. The crop components are surrounding structures; the target building
  is not confirmed. No local 2048/4096 comparison is justified.
