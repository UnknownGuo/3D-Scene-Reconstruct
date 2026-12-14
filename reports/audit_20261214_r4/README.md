# R4 — real geometry diagnosis and L0-C acceptance

Branch: `audit/t01-r2` (Mac review) / `audit/t01-r4` (lab worktree)
Baseline: `393177c` (106/106 pytest, v4 12/12)
This round did **not** run SfM, full-A PatchMatch, full-A fusion, 4096, or T16.

## Verdicts

| area | verdict |
|---|---|
| T14 full A | **BLOCKED** — `lab-5090` offline; `D:\colmap_fullA\dense_2048` unreachable |
| T14 local 50/80 | **PASS** — 50/50 and 80/80 paired; normals finite/unit at valid depth |
| T14 cluster_0859 | **FAIL** — 20/47 depth maps have no positive pixel |
| T15 target identity | **BLOCKED** — candidate A (`id18`) evidence strong; user confirmation + independent manual triangulation still missing |
| T15 C1 SfM | **PASS** — 101 views, 12/12 sectors, 1.18 px reprojection |
| T15 C2 depth | **FAIL** — roof 0% ≥3-view coverage, west 1.9%, north 20.5%, south 40.5% |
| T15 C3 cloud | **FAIL** — no roof points in existing clouds; single-side bias |
| T15 C4 mesh | **FAIL** — ~11.8% envelope, 8 components, bridging faces |
| T15 C5 attribution | **PASS** — first failure is C2, driven by frame/source selection; 2048 roof15 test proves roof is recoverable at 2048 |
| L0-C new target | **NOT_RUN** — target confirmation pending; union carrier now covers roof+south+north, west/east weak; no vote was run |
| L0-C old five frames | **FAIL** (historical) — observed 19,003 / inferred 66,722 / unknown 333,513; not the target building |
| 4096 | **NOT_RUN** — not justified by evidence; no user approval |
| T16 | **FROZEN** |

## The eight answers

### 1. Is full-A geometric data fusion-ready?

**Cannot be established (BLOCKED).** The 1451-file workspace is on the offline
Windows 5090; no read-only inventory, PatchMatch end log or fusion input log is
available.  Do not transfer the local 50/80 PASS to full A.  Locally, the
existing 50/80 workspaces are **not** fusion-ready for the target building:
the 80-frame cloud is south-biased and has no roof; the 50-frame cloud is
multi-side but sparse and has no roof.

### 2. Is g995 accurately localized to the real target building?

**Partially — candidate A (`id18`) is identified, but not marked PASS.**
`g995` is a photo tail number, not a building number or global index.  Four
`*_0995.JPG` files exist; the seed is `DJI_20260730085940_0995.JPG` (index
**994**), while index 995 is a different val image and the target50 table's
0995 is index 1993.  The old point is the 80-frame **mesh centroid**, not a
surface: at the seed pixel the visible surface is 105.3 m away while the point
is 147.5 m; in the near-nadir 0729 it lands on the playground.

Candidate A is the long slab immediately **south of the blue playground**
(`id18`, `x[-26.1,17.2]`, `y[328.9,349.2]`, top ≈ -27, ground ≈ -108.3,
height ≈ 81–83 m).  Candidate B is the north slab across the playground
(`id40`).  Evidence: seed 0995 sees A's south facade; 0713 sees A's
north/east side across the playground; 0330 sees A's roof.  Control points
are COLMAP sparse points (multi-view, 1.18 px mean reprojection), not
independent manual picks from held-out views.  **User confirmation of A vs B
is required** before T15/L0-C can be marked PASS.

### 3. Where does the target geometry first fail?

**C2 — geometric depth**, not SfM, coordinates, fusion or Poisson.  C1 is
healthy: 101 views, 12/12 azimuth sectors, 1.18 px mean reprojection, 11,615
sparse points in ROI.  C2 on building surfaces: roof **0%** of cells with ≥3
valid views (121 views tested), west 1.9%, north 20.5%, south 40.5%.  C3 and
C4 inherit this: no roof points, single-side clouds, 8 mesh components.

### 4. What can the existing 2048 data achieve?

- Existing 5/50/80 products: partial facades only; no roof; target50 Poisson
  covers ~1,315 m² of a ~11,169 m² envelope (~11.8%) in 8 components; fullA mesh
  is 6.1 m (P50) away from the dense cloud.
- **Controlled 2048 roof15** (15 roof-visible frames, explicit sources):
  roof ≥3-view coverage **0% → 26.0%**, 69,144 roof-band points, 684 m² roof
  mesh, 490k faces, mesh-to-fused P50 0.11 m.
- **25-frame union at 2048** (roof15 + 10 south frames): roof ≥3-view
  **26.1%**, south **39.1%**, north 21.6%, 380,814 fused points, 9,132 m²
  mesh (~81.8% of the envelope), roof mesh 805 m², main component 800,917 of
  809,928 faces.  So **2048 can reconstruct roof + south + north when the
  right views are used**; east/west stay weak (west ≥3-view 0%).

### 5. Can the current geometry carrier support reliable per-face semantic voting?

**Not yet.**  The existing carrier has no roof, almost no north/west depth, 8
components and only ~11.8% of the envelope; voting on it would be voting on
Poisson bridging, not observed surfaces.  The 2048 union carrier covers roof +
south + north (26/39/22% ≥3-view, main component 99%), but east/west remain
weak (west 0%) and the target identity is unconfirmed.  L0-C is therefore
**NOT_RUN**, not passed; the carrier is close enough that an east/west add-on
is the next cheap test, not 4096.

### 6. Did L0-C really pass?

**No.**  New target L0-C is **NOT_RUN**: the target is unconfirmed and the
existing carrier fails C2–C4; the union carrier is usable for roof/south/north
but still weak on east/west.  The task forbids acceptance on a partial or
unconfirmed carrier.  The old five-frame run is **FAIL** and is not the target
building; it is preserved only as a regression baseline.

### 7. Is there enough evidence to justify a local 4096 experiment?

**No.**  The controlled 2048 tests recovered roof + south + north; resolution
was not the blocker.  A 4096 run would only address the remaining east/west
gap, and 4096 on the 12 GB 3060 is likely to exceed memory; it would need the
5090 and explicit approval.

### 8. If it still fails, what is the cheapest highest-value next experiment?

The union already covers roof + south + north at 2048.  The cheapest next
step is therefore **add 3–5 east/west views to the same 25-frame union at
2048** (one local PatchMatch/fusion run) and re-measure west/east ≥3-view
coverage and components.  If that closes the shell, run L0-C on the confirmed
target; 4096 is still not needed.  Only if east/west remain at 0% with
adequate views should a 4096 run on the same fixed frame set be proposed
(5090 + approval).

## Evidence layout

- `environment.json` — hosts, versions, GPU/disk, inputs, g995 clarification.
- `task_status.csv` — per-task PASS/FAIL/BLOCKED/NOT_RUN.
- `experiment_log.md` — commands, failures, retries, runtimes.
- `failure_analysis.md` — hypotheses tested and rejected.
- `T14_inventory/` — CSVs, manifests, charts, T14 README.
- `T15_target_localization/` — g995 trace, candidate figure, ROI, C1.
- `T15_geometry_diagnosis/` — C1–C5, roof15 result, visualizations.
- `L0C_real_scene/` — NOT_RUN rationale, old baseline.
- `regression/` — 106/106 and v4 12/12.
- `next_step_recommendation.md` — prioritized next experiments.

## Commit / push

Mac worktree: `/Users/unknown_guo/Documents/南航读博/19.code/3D-Scene-Reconstruct-audit`
Commit and push hash are recorded in `regression/README.md` and the final
message after the Mac commit (push is Mac-only per AGENTS.md).
