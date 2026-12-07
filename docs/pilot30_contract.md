# Pilot-30 contract (frozen 2026-12-07)

## Entrypoints (current)
- Gate2 vocab: `pipeline/gate2_vocab.py`
- Gate3 2D: `pipeline/gate3_segment.py` (flat v3.0 baseline)
- Gate3 3D: `pipeline/gate3_vote.py` (deterministic fixes; not run this round)
- Pilot harness: `pipeline/gate3_pilot30.py`
- Config: `configs/default.yaml`
- VLM prompt: `configs/vocab_system_prompt.md`

## Frozen 30 frames + 4 error frames
- `stage1_sem/pilot_30/frozen/pilot_30_frames.csv` (30, from fps_selection.json; order unchanged)
- `stage1_sem/pilot_30/frozen/pilot_compare_frames.csv` (g1407/g1673/g3101/g3173)
- ROI: full frame `[0,0,1,1]` for all 4 (`roi_manifest.json`)

## Geometry inputs
See `frozen/geometry_inputs.json` (poses_local.json, vocab v3, fps json, manifest, terra dir, photo root) with SHA1 for regular files.

## Pre-registered error red lines
See `frozen/error_manifest.json`. Old v1 numbers from the audit; new v3.0 flat numbers from the 30-image pilot. All four currently PASS the pre-registered red lines; the hierarchical v4 must re-pass them without regression.

## Rules
- Runtime outputs only under `stage1_sem/pilot_30/`; old npz/overlay/formal outputs read-only.
- No 593-frame full run, no 3D vote this round.
- Flat v3.0 is the pre-hierarchy baseline; hierarchical v4 will be compared on the same frames/ROI.
