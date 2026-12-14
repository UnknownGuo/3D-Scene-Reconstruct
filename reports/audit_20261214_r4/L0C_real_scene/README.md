# L0-C real scene — new target (NOT_RUN)

## Decision

**NOT_RUN.**  The task requires L0-C only after the target identity is confirmed
and the geometry carrier is basically reliable.  This round:

- target candidate A (`id18`) is photo/geometry-consistent but still awaiting
  user confirmation (see `../T15_target_localization/README.md`);
- the existing 2048 carrier fails C2–C4 (roof 0% ≥3-view, no roof points,
  ~11.8% envelope);
- the **full-A 2048 data** now passes C2 on all surfaces (roof 65.8% ≥3-view),
  and the full-A photometric cloud + local ROI Poisson gives a continuous
  carrier (3.54M ROI points, 423k roof band, 4.29M mesh faces, main component
  99%, roof-top 644 m², distance P50 0.05 m);
- however, that carrier is **photometric**, not the formal full-A geometric
  fusion (the existing `fused.ply` predates the geometric pass completion), and
  the target is still candidate A pending your confirmation.  Running L0-C now
  would either accept a photometric carrier as geometric or accept an
  unconfirmed target; both are prohibited.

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
