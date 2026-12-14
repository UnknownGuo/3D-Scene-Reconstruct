# Next-step recommendation

## 1. Confirmation needed from the user (blocking T15/L0-C)

Confirm the target building:

- **A (recommended): `id18`**, the long slab immediately south of the blue
  playground.  Seed photo `DJI_20260730085940_0995.JPG` (index 994) sees its
  south facade; 0713 sees its north/east side across the playground; 0330 sees
  its roof.
- **B: `id40`**, the north slab across the playground
  (`x[-61.9,-15.9]`, `y[382.4,404.4]`).

Figure: `T15_target_localization/candidate_map.png` (A/B footprints, playground, cameras) and `candidate_buildings.jpg` (photo panels).

If B is intended, C2–C4 must be recomputed for B; do not reuse A's numbers.

## 2. Completed controlled experiments

- **roof15 at 2048**: roof ≥3-view 0% → 26.0%, 69,144 roof points, 684 m²
  roof mesh.  This rules out resolution as the first cause.
- **union 25 at 2048**: roof 26.1%, south 39.1%, north 21.6%, 380,814 points,
  9,132 m² mesh (~81.8% envelope), main component 99%.  This is a usable
  roof+south+north carrier; west/east remain weak (west ≥3-view 0%).

## 3. Lowest-cost, highest-information next experiment

**Add 3–5 east/west views to the same 25-frame union at 2048** and re-run the
local PatchMatch/fusion.  Measure west/east ≥3-view coverage, roof/south/north
retention and mesh components.  If it closes the shell, freeze the carrier and
run L0-C once the target is confirmed.  Still no 4096.

## 4. After that

1. Freeze `acceptance_spec.yaml`: roof/facade coverage thresholds, seam
   tolerance, mesh distance, resource budget, target ROI.  Do not lower them
   after seeing results.
2. When `lab-5090` is online, run the 1451-pair T14 inventory and verify the
   geometric `stereo_fusion` input source and PatchMatch end log.  Do not call
   full-A fusion ready until this passes.
3. Only then run the new L0-C on the target frame set, with clean/resume
   parity and per-face ledgers.
4. T16 stays frozen until the geometry carrier and L0-C pass.

## 5. What not to do

- Do not start full-A PatchMatch/fusion or 4096 without the union/east-west
  result and explicit user approval.
- Do not replace the target with a better-looking building.
- Do not count inferred faces as observed or remove unknown regions.
- Do not lower the observed definition or thresholds to manufacture a pass.
