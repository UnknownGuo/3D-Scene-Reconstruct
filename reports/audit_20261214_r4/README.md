# R4 — real geometry diagnosis and L0-C acceptance

Branch: `audit/t01-r2` (Mac review) / `audit/t01-r4` (lab worktree)
Baseline: `393177c` (106/106 pytest, v4 12/12)
This round did **not** run SfM, full-A PatchMatch, full-A fusion, 4096, or T16.

## Verdicts

| area | verdict |
|---|---|
| T14 full A data | **PASS** — 1451/1451 geometric depth+normal, 0 empty, all 2048x1355, normals unit |
| T14 full-A fusion | **FAIL for reuse** — `fused.ply` written 16:58, geometric pass ended 22:46; it is the photometric/pre-completion product, not final geometric fusion |
| T14 local 50/80 | **PASS** — 50/50 and 80/80 paired; normals finite/unit at valid depth |
| T14 cluster_0859 | **FAIL** — 20/47 depth maps have no positive pixel |
| T15 target identity | **BLOCKED** — candidate A (`id18`) evidence strong; user confirmation + independent manual triangulation still missing |
| T15 C1 SfM | **PASS** — 101 views, 12/12 sectors, 1.18 px reprojection |
| T15 C2 depth | **PASS at full A** — roof 65.8% ≥3-view, all façades 43–54%; **subset 50/80 FAIL** (roof 0%, west 1.9%) |
| T15 C3 cloud | **PASS at full A photometric** — 3.54M ROI points, 423k roof band; subset clouds fail |
| T15 C4 mesh | **PASS diagnostic** — local full-A ROI Poisson 4.29M faces, roof-top 644 m², main component 99%; existing full-A mesh is stale/photometric |
| T15 C5 attribution | **PASS** — subset C2 failure is frame/source selection; full-A C2 passes; remaining gap is full-A geometric fusion provenance |
| L0-C new target | **NOT_RUN** — target confirmation pending; full-A photometric ROI Poisson is continuous but not the formal geometric carrier; no vote was run |
| L0-C old five frames | **FAIL** (historical) — observed 19,003 / inferred 66,722 / unknown 333,513; not the target building |
| 4096 | **NOT_RUN** — not justified by evidence; no user approval |
| T16 | **FROZEN** |

## The eight answers

### 1. Is full-A geometric data fusion-ready?

**Data: yes. Product: not yet.** The 5090 was online this attempt; the fixed
inventory passes 1451/1451 (0 empty, all 2048x1355, depth 1ch / normal 3ch,
normals unit; depth valid min 28.9%, median 94.69%).  PatchMatch exited 0 after
630.5 min; its log has two passes: photometric 1451 views with
`geom_consistency: 0` and geometric 1451 views with `geom_consistency: 1`
(16:42–22:46), so the second pass did run with consistency enabled.  More
importantly, `fused.ply` was
written at **16:58**, while the geometric pass ran **16:42–22:46**; it cannot
be a fusion of the completed geometric set, and `RUN_SUMMARY.md` says the
formal fusion was photometric.  A correct full-A geometric fusion has not been
run (forbidden this round).  Locally, the 50/80 clouds are also not suitable
for the target (80 south-biased/no roof; 50 sparse/no roof).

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

At the **50/80-subset scale**, C2 geometric depth: roof **0%** of cells with
≥3 valid views (121 views tested), west 1.9%, north 20.5%, south 40.5%; C3/C4
inherited this.  At **full-A scale** (after the 5090 came online), the same C2
method on 1451 geometric maps gives roof **65.8%**, south 54.4%, north 43.3%,
west 49.5%, east 50.2% ≥3-view.  So the earliest failure was **subset frame/
view selection**, not SfM or resolution; the remaining formal gap is that no
full-A **geometric** fusion exists over the completed maps (the existing
`fused.ply` is the pre-22:46 photometric product).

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
- **Full-A 2048**: C2 passes all surfaces (roof 65.8% ≥3-view).  The existing
  full-A photometric cloud has 3.54M points in the ROI and 423k in the roof
  band; a **local ROI Poisson** on it gives 4.29M faces, main component 99%,
  roof-top 644 m², walls 7,494 m², distance P50 0.05 m, with a visually
  continuous roof/facade.  This is a usable 2048 carrier; it is photometric,
  not the final geometric fusion.

### 5. Can the current geometry carrier support reliable per-face semantic voting?

**Conditionally yes, but not as a formal acceptance yet.**  The existing
target50/colmap80 carriers fail (no roof, 8 components, ~11.8% envelope).  The
full-A photometric cloud + local ROI Poisson is a continuous roof/facade mesh
(4.29M faces, main component 99%, roof-top 644 m², distance P50 0.05 m), so
per-face voting is technically supportable.  But (a) the target is still
candidate A pending your confirmation, and (b) the mesh comes from the
photometric cloud, not a full-A geometric fusion.  L0-C is therefore
**NOT_RUN**; once A is confirmed and a geometric/local carrier is frozen, the
vote can run without lowering any threshold.

### 6. Did L0-C really pass?

**No.**  New target L0-C is **NOT_RUN**: the target is unconfirmed, and the
full-A carrier is photometric rather than the formal geometric fusion.  The
full-A photometric ROI Poisson is geometrically continuous and could support a
vote once a formal geometric carrier is frozen and A is confirmed.  The task
forbids acceptance on an unconfirmed target or a non-geometric carrier.  The
old five-frame run is **FAIL** and is not the target building; it is preserved
only as a regression baseline.

### 7. Is there enough evidence to justify a local 4096 experiment?

**No.**  Full-A 2048 C2 passes all surfaces (roof 65.8% ≥3-view) and a local
2048 Poisson already produces a continuous carrier.  Resolution is not the
blocker.  4096 on the 12 GB 3060 is likely to exceed memory and would need the
5090 + explicit approval; it should only be considered if a formal 2048
geometric carrier fails with adequate views.

### 8. If it still fails, what is the cheapest highest-value next experiment?

With the 5090 online, the cheapest high-value step is a **local geometric
fusion over a selected target frame set using the already-completed full-A
geometric depth maps** (no PatchMatch; e.g. 40–60 views covering roof + four
façades), followed by local Poisson and the same C2–C4 checks.  This produces
a formal geometric carrier rather than a photometric one.  If it passes, run
L0-C after you confirm A.  4096 is still not needed; only if this local
geometric carrier fails with adequate views should a 4096 run on the same
frames be proposed.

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
