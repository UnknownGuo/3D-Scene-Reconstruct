# T15 geometry diagnosis — id18 (candidate A)

ROI: `x[-26.1,17.2]`, `y[328.9,349.2]`, `z[-108.3,-27.4]` in
`terra_local_metric`.  The `colmap80_2048/sparse` model is already expressed in
this frame: its camera centres match `poses_local.json` to <1e-3 m, so no extra
rigid transform is applied for projection.  Ground `z≈-108.3`; roof top
`z≈-27.4` (full-A mesh) / `-25.0` (sparse); height ~81–83 m.  Candidate A is
pending user confirmation (see `../T15_target_localization/README.md`).

## C1 — SfM and camera poses: healthy

| metric | value |
|---|---|
| registered images in model | 1451 |
| views with the building inside the frame | **101** |
| azimuth sectors (30°) with views | **12 / 12** |
| distance to building centre P10/P50/P90 | 84.2 / 135.0 / 200.5 m |
| optical-axis angle P50 | 21.4° |
| camera-centre baseline P90 | 261.0 m |
| sparse points inside ROI | **11,615** |
| sparse z bins (ground/low/mid/upper/top) | 3261 / 2073 / 3201 / 2060 / 1020 |
| sparse points near S/N/W/E faces | 3778 / 1667 / 822 / 1386 |
| COLMAP mean reprojection error P50/P90/max | **1.18 / 1.97 / 3.84 px** |

The SfM layer has multi-side coverage, adequate baselines and sub-2-px
reprojection.  It is **not** the first failing layer.

## C2 — Geometric depth: first failure

Per-surface sampling at 1 m, depth must be finite, positive and within 3 m of
the projected surface.  "Coverage ≥1/≥3" counts ROI surface cells with at least
one / three valid views (not whole-image averages).

| surface | cells | views tested | median view fraction | cells ≥1 view | cells ≥3 views |
|---|---:|---:|---:|---:|---:|
| south facade | 3,564 | 82 | 4.45% | **50.95%** | **40.46%** |
| north facade | 3,564 | 32 | 3.39% | 42.28% | 20.45% |
| west facade | 1,701 | 36 | 0.85% | 18.69% | **1.88%** |
| east facade | 1,701 | 43 | 0.46% | 33.92% | 13.46% |
| **roof** | 924 | 121 | **0.0%** | **18.51%** | **0.0%** |

The roof has **no cell with three valid views**, although 121 registered views
were tested; the west facade is almost as bad.  The south facade is the only
surface with usable multi-view depth.  This is the first layer where the
target building fails.

### Full-A cross-check (same C2 method, 1451 depth maps)

The 5090 came online after the subset diagnosis.  Running the same per-surface
C2 method on the full-A geometric depth maps (1451 views, model
`D:\\colmap_fullA\\dense_2048\\sparse`, same ROI) gives:

| surface | views tested | cells ≥1 view | cells ≥3 views |
|---|---:|---:|---:|
| south | 1163 | 56.68% | **54.41%** |
| north | 239 | 48.48% | **43.29%** |
| west | 909 | 55.20% | **49.50%** |
| east | 331 | 55.32% | **50.15%** |
| **roof** | 1451 | **77.38%** | **65.80%** |

So **C2 is healthy at full-A scale**; the 0% roof / 1.9% west result is a
property of the 50/80-frame subsets, not of the 2048 full-A depth data.  The
first failure in the earlier pipeline was therefore **frame/view selection in
the subset workspaces**, not the sensor or COLMAP resolution.

Caveat: the full-A PatchMatch log prints `geom_consistency: 0` despite
requesting 1; the depth maps are complete but not left-right filtered as
requested.  This is a data-quality caveat, not a missing-file issue.

## C3 — Fused point cloud: inherits C2

| workspace | points in ROI | ground ≤ -100 | roof band ±3 m | z max |
|---|---:|---:|---:|---:|
| target50 fused | 7,407 | 4,315 | **0** | -38.3 |
| colmap80 fused | 132,467 | 6,298 | **0** | -42.1 |

- `colmap80` has 126k building points, but almost all on the **south** facade
  (36.3k within 1.5 m of y=328.9; north band 0); this reproduces the documented
  44/80 south-side bias.
- `target50` is multi-side but sparse: 3,543 points near the north facade,
  only 17 near the south, and **no roof points**.
- Neither fused cloud has points above `z≈-38`, i.e. the top ~10 m of the
  building and the roof are absent.

## C4 — Mesh: inherits C3

| mesh | faces in ROI | area in ROI | components | distance to target50 fused P50/P90/max |
|---|---:|---:|---:|---|
| fullA_mesh.ply | 576 | 8,095.6 m² | 1 | 6.10 / 13.98 / 17.61 m |
| target50 meshed-poisson | 39,577 | 1,314.9 m² | 8 | 0.26 / 0.93 / 2.54 m |

The full-A mesh is far from the dense cloud (P50 6.1 m) and has only 576 faces
in the ROI; it is not a usable surface.  The target50 Poisson mesh follows its
own sparse cloud, but covers only ~1,315 m² of a ~11,169 m² building envelope
(~11.8%) and is split into 8 components.  Roof faces exist (12,661) but only
268.7 m²; most are Poisson bridging in the empty roof gap.

### Full-A cloud and local Poisson (diagnostic, photometric input)

The existing full-A `fused.ply` (162,338,746 points, **photometric**, written
before the geometric pass finished) contains:

| ROI statistic | value |
|---|---:|
| points in id18 ROI | **3,540,491** |
| roof band ±3 m | **423,081** |
| south / north band | 454,074 / 300,419 |
| west / east band | 224,604 / 198,735 |
| ground ≤ -100 | 540,305 |
| z max | **-25.4** |

A local Poisson on this ROI cloud (3.93M points, depth 10, open3d, allowed
local mesh experiment) yields 4,294,591 faces in ROI, area 16,040 m², main
component 4.19M / 4.34M faces, distance to cloud P50 0.05 / P90 0.12 / max
1.43 m.  Z-banded: roof top **644.3 m²**, walls 7,494.0 m², ground 6,401.4 m².
Visual review (`fullA_roi_mesh_viz.png`) shows a continuous roof and facades,
no large floating sheets or cross-gap bridges in the ROI.

This is **not a formal geometric carrier** (input is the photometric cloud, and
the full-A geometric fusion has not been rerun), but it proves the 2048
full-A signal is sufficient for a usable target mesh.  The remaining formal
gap is one local **geometric** fusion over the completed maps, not 4096.

## C5 — attribution (pre-experiment)

Order of evidence:

1. **C2 geometric depth** is the first failing layer: roof has 0% ≥3-view
   coverage; west facade 1.9%; north 20%; south 40%.
2. **C3 fusion** inherits it: no roof points; single-side clouds.
3. **C4 meshing** inherits it: 8 components, ~11.8% envelope, bridging faces.
4. **C1 SfM/pose is healthy**: 101 views, 12 sectors, 1.18 px reprojection;
   coordinate transform residual 2.6e-13 m (fitted, not independent).
5. Resolution/4096 is **not** supported as the first cause by this evidence;
   the 2048 roof-focused experiment below tests whether view selection alone
   can recover roof depth before any 4096 proposal.

## 2048 roof-focused experiment — PASS (roof recoverable at 2048)

15 frames where the sparse roof point projects inside, a local 2048
`patch_match_stereo` (explicit 14 sources/view) + geometric fusion + Poisson
run in `roof15_2048/`.  No full-A, no 4096.

| metric | baseline colmap80 | roof15 2048 |
|---|---:|---:|
| roof cells ≥1 view | 18.51% | **40.80%** |
| roof cells ≥3 views | **0.00%** | **25.97%** |
| north cells ≥3 views | 20.45% | 21.58% |
| south cells ≥3 views | 40.46% | 1.23% (trade-off) |
| fused points in ROI | 132,467 | **246,193** |
| roof-band points (±3 m) | 0 | **69,144** |
| fused z max | -42.1 | **-25.5** |
| mesh faces / area in ROI | — | 490,132 / 7,270.9 m² |
| roof area (|nz|>0.7) | — | 684.2 m² |
| components | — | 27 (main 482,938 faces) |
| mesh-to-fused distance P50/P90 | — | 0.11 / 0.49 m |

This is the controlled 2048 test: **view/source selection alone recovers roof
depth and roof geometry at 2048**.  It also shows the trade-off — the roof15
set loses the south facade (south ge3 1.2%), so a usable carrier needs a union
of roof-visible and south-visible frames, not 4096.

### Union at 2048 — PASS for roof + south + north

25 frames = roof15 + 10 highest-south-coverage frames, same explicit-source
setup, local 2048 fusion + Poisson (`roofsouth25_2048/`).

| metric | colmap80 baseline | roof15 | **union 25** |
|---|---:|---:|---:|
| roof ≥3-view coverage | 0.00% | 25.97% | **26.08%** |
| south ≥3-view coverage | 40.46% | 1.23% | **39.11%** |
| north ≥3-view coverage | 20.45% | 21.58% | **21.58%** |
| east / west ≥3-view | 13.46 / 1.88% | 0 / 0% | **4.53 / 0.00%** |
| fused points in ROI | 132,467 | 246,193 | **380,814** |
| roof-band points | 0 | 69,144 | **69,097** |
| south / north band points | 36,331 / 0 | 1,596 / 48,962 | **31,045 / 48,607** |
| mesh faces / area | — | 490,132 / 7,270.9 m² | **809,928 / 9,131.9 m²** |
| roof mesh area | — | 684.2 m² | **805.0 m²** |
| components | — | 27 (main 482,938) | **28 (main 800,917)** |
| mesh-to-fused P50/P90 | — | 0.11 / 0.49 m | **0.08 / 0.37 m** |

The union recovers roof + south + north at 2048 and covers ~9,132 m² of the
~11,169 m² envelope (~81.8%).  East/west remain weak (no ≥3-view west cells) and
the mesh still has 27 small satellite components, so this is a **usable
diagnostic carrier for roof/south/north**, not a complete shell.  No 4096 was
needed to reach it.

## C5 — attribution (final)

The evidence now separates subset failure from full-A capability:

1. **At the 50/80-subset scale, C2 is the first failing layer**, driven by
   per-view frame selection (roof 0% ≥3-view, west 1.9%), not by SfM,
   coordinates or resolution.
2. **At full-A scale, C2 passes**: 1451 geometric maps give roof ≥3-view
   **65.8%**, south 54.4%, north 43.3%, west 49.5%, east 50.2%.  The subset
   failure was a view-selection failure, not a sensor/resolution limit.
3. **Full-A photometric cloud carries the target**: 3.54M points in ROI,
   423k in the roof band; a local Poisson on it gives 4.29M ROI faces, main
   component 4.19M, roof-top 644 m², walls 7,494 m², distance P50 0.05 m, with
   continuous roof/facades in visual review.
4. **Remaining formal gap is C3 provenance**: no full-A geometric fusion over
   the completed 1451 maps; `fused.ply` is the pre-22:46 photometric product.
   Target identity is also unconfirmed.  Re-running geometric fusion (or a
   local geometric fusion over selected frames) is the next step, not 4096.
5. 4096 is **not** justified: 2048 full-A depth passes and a 2048 local Poisson
   already produces a usable target mesh.  A 4096 run would only be justified
   after the formal geometric carrier fails with adequate views.

## Visual evidence

- `id18_points_top.png` — fused points (red target50, blue colmap80), ROI, playground.
- `id18_points_side.png` — height distribution; roof gap above z≈-40.
- `id18_mesh_vs_points.png` — full-A mesh vs colmap80 points.
- `fullA_roi_mesh_viz.png` — full-A ROI local Poisson (continuous roof/facades).
- `../T15_target_localization/candidate_buildings.jpg` — candidate A/B.
