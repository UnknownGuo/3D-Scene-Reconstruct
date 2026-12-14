# T15 target localization — g995 and the blue playground

## 1. What "g995" actually is

`g995` is **a photo tail number, not a building number and not global index 995**.

The full manifest contains four `*_0995.JPG` files:

| filename | global_index | flight | split | in A |
|---|---:|---|---|---:|
| `DJI_20260730085940_0995.JPG` | **994** | 0833_001 | train | 1 |
| `DJI_20260730085941_0996.JPG` | 995 | 0833_001 | val | 1 |
| `DJI_20260730091701_0995.JPG` | **1993** | 0833_002 | train | 1 |
| `DJI_20260730100507_0995.JPG` | 3641 | 0924_006 | train | 0 |

The project record (`target_building_round1.md`, `miniA27_run.md`,
`fullA_RUN_SUMMARY.md`) uses `DJI_20260730085940_0995.JPG` (global index **994**)
as the seed.  At the same time, `target_building_selection.csv` row 12 uses
`DJI_20260730091701_0995.JPG` (index 1993) — the *other* 0995.  Treating
"g995" as global index 995 silently points at `DJI_...085941_0996.JPG`, a
different val image.  This mismatch is the first root cause of the old target
confusion.

## 2. What the old point is

Old point `(-25.8, 366.2, -71.2)` is the **centroid of the 80-frame co-visibility
mesh**, not a measured building surface (confirmed by `target_building_round1.md`
and the antigravity review).  In the near-nadir frame `0729` it projects onto
the blue playground; in the seed `0995` it projects onto a facade only because
the building is between the camera and the point.

At the seed image, the visible surface at the old point's pixel is at depth
**105.3 m**, while the point is at **147.5 m**; the back-projected surface is
`(-11.7, 329.6, -50.8)`, i.e. the south facade of the slab `id18`.  The old
point is therefore **inside/behind the building**, over the playground, not on
a surface.

## 3. Target candidate A — `id18`, the south slab

Evidence:

1. The seed photo 0995 looks north from `C=(23.6, 238.4, 0)`; the facade filling
   the frame at the old point's pixel is at `y≈329.6`, the south face of `id18`.
2. `id18` is a long slab immediately **south of the blue playground**:
   footprint `x[-26.1, 17.2] m`, `y[328.9, 349.2] m`; the playground centre is
   16.3 m north of its north facade.  This matches "g995 附近、靠近蓝色游乐场
   的长条灰白色板楼".
3. Height: sparse points and the full-A mesh put the top at `z≈-27` … `-25`,
   ground at `z≈-108.3`, i.e. **~81–83 m** of building height.  Sparse points
   cover south/north/west/east faces and five height bins (C1 report).
4. Seed photo 0995 sees the **south** facade; photo 0713 (east-north-east)
   sees the **north/east** sides across the playground; `0330` shows the
   **roof** and parapet.  The three views are mutually consistent with one
   slab, not with the opposite slab `id40`.

Candidate B — `id40` (north slab, `x[-61.9,-15.9]`, `y[382.4,404.4]`) — is the
neighbour **across** the playground.  In the near-nadir 0729 image it appears
on the other side of the playground; it is not what the seed 0995 looks at.

## 3b. Multi-view feature projections

Seven fixed id18 features were projected with the verified 2048 camera model;
full pixel/depth records are in `feature_projections.csv`.  In-frame summary:

| feature (local) | seed 0995 | 1993 | 0713 | 0330 | 0030 | 0729 |
|---|---:|---:|---:|---:|---:|---:|
| roof_nw (-25.0,349.0,-27.5) | out | **in** | out | **in** | out | out |
| roof_ne (16.0,349.0,-27.5) | out | out | out | **in** | out | out |
| roof_center (-4.5,339.0,-27.5) | out | **in** | out | **in** | **in** | out |
| south_mid (-4.5,329.0,-65.0) | **in** | **in** | **in** | **in** | **in** | out |
| north_mid (-4.5,349.2,-65.0) | **in** | **in** | **in** | **in** | **in** | **in** |
| west_mid (-26.1,339.0,-65.0) | **in** | **in** | **in** | **in** | **in** | **in** |
| playground (-25.8,366.2,-108.3) | **in** | out | **in** | **in** | **in** | **in** |

The roof points are visible in 0330/1993/0030, the facades in all side views,
and the playground in the seed/near-nadir views.  This is a reprojection
consistency check on fixed features, not an independent manual triangulation;
T15 localization remains BLOCKED pending user confirmation and manual picks.

## 4. Status and what is still missing

- **Candidate identification: strong photo/geometry evidence for A (`id18`).**
  The candidate comparison figure is
  `candidate_buildings.jpg` (panels 0729 / 0713 / 0995; red=A, blue=B, green
  cross=playground).
- **Not yet an independent survey-grade localization.**  The control points are
  COLMAP sparse points (multi-view triangulation, mean reprojection P50 1.18
  px, P90 1.97 px); no manual image picks from held-out views and no external
  control network.  Per the task, T15 localization is therefore **not marked
  PASS**.
- **User confirmation is requested**: if the intended building is B (`id40`),
  all downstream C/D results must be recomputed; do not silently switch.

## 5. Files

- `candidate_map.png` — top-view map: A (red, south slab), B (blue, north
  slab), playground (green circle), camera positions and north arrow.
- `candidate_buildings.jpg` — A/B roof outlines on 0729 / 0713 / 0995 photo
  panels (partial outlines where the roof is at the frame edge).
- `seed994_overview.jpg`, `seed994_crop2400.jpg` — seed photo context/facade.
- `id18_roof_0330_s.jpg` — roof/parapet view.
- `C1_camera_sparse.json` — 101 views, 12 sectors, reprojection errors.
- `../../scratch/r2/t15_geometry.py` output — old-point projection statistics.
