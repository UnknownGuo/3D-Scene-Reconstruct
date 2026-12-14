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

## 2. Completed experiments (5090 online)

- **Full-A T14**: 1451/1451 depth+normal, 0 empty, all 2048×1355, normals
  unit; PatchMatch exit 0, 1451 geometric outputs.  Data PASS.
- **Full-A C2**: roof 65.8%, south 54.4%, north 43.3%, west 49.5%, east 50.2%
  ≥3-view.  The earlier 50/80 C2 failure was subset view selection, not data.
- **Full-A photometric cloud**: 3.54M points in the id18 ROI, 423k roof band.
- **Local full-A ROI Poisson**: 4.29M faces, main component 99%, roof-top
  644 m², walls 7,494 m², distance P50 0.05 m, visually continuous.

## 3. Lowest-cost, highest-information next experiment

**Local geometric fusion over a selected target frame set from the completed
full-A geometric depth maps** (no PatchMatch; e.g. 40–60 views covering roof +
four façades), then local Poisson and C2–C4.  This is cheap on the 5090 and
produces a formal **geometric** carrier instead of the current photometric one.
Choose frames from the full-A C2 list (roof/side coverage), not from target50.

## 4. After that

1. Freeze `acceptance_spec.yaml`: roof/facade coverage thresholds, seam
   tolerance, mesh distance, resource budget, target ROI.  Do not lower them
   after seeing results.
2. Confirm target A/B; if B, recompute C2–C4.
3. Run L0-C on the confirmed target and the frozen geometric carrier, with
   clean/resume parity and per-face ledgers.
4. T16 stays frozen until the geometry carrier and L0-C pass.

## 5. What not to do

- Do not start full-A PatchMatch/fusion or 4096 without the union/east-west
  result and explicit user approval.
- Do not replace the target with a better-looking building.
- Do not count inferred faces as observed or remove unknown regions.
- Do not lower the observed definition or thresholds to manufacture a pass.
