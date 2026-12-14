# L0-C real scene — new target (NOT_RUN)

## Decision

**NOT_RUN.**  The task requires L0-C only after the target identity is confirmed
and the geometry carrier is basically reliable.  This round:

- target candidate A (`id18`) is photo/geometry-consistent but still awaiting
  user confirmation (see `../T15_target_localization/README.md`);
- the existing 2048 carrier fails C2–C4 (roof 0% ≥3-view, no roof points,
  ~11.8% envelope);
- the new **local union carrier** (`roofsouth25_2048`) now covers roof 26.1%,
  south 39.1% and north 21.6% ≥3-view, with 380,814 points and a 9,132 m²
  Poisson mesh (main component 800,917 / 809,928 faces).  This is usable for
  roof/south/north, but **east/west are still weak** (west ≥3-view 0%) and the
  target identity is not yet confirmed.  Running L0-C now would either leave
  large unknown patches or tempt a pass on a partial carrier; both are
  prohibited.

## Old five-frame baseline (preserved, not overwritten)

R3 numbers, same target50 and five frames (`1708/1709/1711/1713/1716`):

- 419,238 faces; observed 19,003 (4.53%), inferred 66,722, unknown 333,513.
- Face 366378 (building) is observed; per-frame weights sum to 0.14953538.
- The sample is the playground/courtyard area, **not the target building**; it
  cannot be reused as L0-C for `id18`.

## Preconditions for the new L0-C

1. User confirms candidate A (`id18`) or B (`id40`); ROI re-frozen accordingly.
2. Carrier gate: C2 roof ≥3-view cell coverage ≥30% (provisional, to be frozen
   in `acceptance_spec.yaml`), and fused cloud/mesh cover roof + at least two
   façades without bridging components.
3. A train-only frame set that actually sees the target roof/facades (the
   roof15 list is a starting point) is frozen.
4. Segmentation clean/resume parity is re-run on that frame set; no val/test
   in semantic vote.
5. Vote reports per-surface area/faces, observed/inferred/unknown, per-face
   valid frames, class, confidence, smoothing changes, and a per-face ledger
   with the actual contributing pixel (not the centroid query).

## What will be delivered when it runs

`L0C_real_scene/` will contain: frame table, seg summary, vote summary,
per-surface CSV, attribute NPZ hash, success/error/unknown face ledgers,
source+overlay images, and a `PASS/FAIL` row against the frozen spec.  Until
then, no L0-C pass is claimed.
