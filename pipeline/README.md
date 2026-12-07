# pipeline/ — Gate 2~3 canonical code

All paths, thresholds and class parameters live in `configs/default.yaml` and
`01_scene_vocab.json`. `gate0/ gate1/ gate2/ gate3/` are kept as read-only archives.

## Gate 2

```bash
# validate + freeze 20-class vocab, repair fps thumb paths
python pipeline/gate2_vocab.py

# rebuild manifest/FPS/contact sheet (optional)
python pipeline/gate2_manifest_fps.py
```

- VLM system prompt: `configs/vocab_system_prompt.md`
- Frozen vocab: `paths.vocab` (default `stage1_sem/gate2/01_scene_vocab.json`)
- Validation report: `stage1_sem/pilot_30/vocab_validation_report.json`

## Gate 3 — 30-image pilot (no full run)

```bash
python pipeline/gate3_pilot30.py --run
```

Outputs under `stage1_sem/pilot_30/`:

- `gate3/{A,B}_02_frames_selected.csv` — 30 FPS + 4 audit frames
- `seg/{A,B}/seg_*.npz` + `overlay.jpg` — 2D segmentation
- `seg/seg_summary.json`
- `pilot_30_summary.csv` — 30 rows + AVERAGE
- `pilot_compare_summary.csv` — g1407/g1673/g3101/g3173
- `compare/compare_g*.jpg` + `compare_grid.jpg` — old vs new overlays

## Gate 3 — full (after pilot approval)

```bash
python pipeline/gate3_frame_select.py
GATE_DIR=... SEG_OUT=... SEG_REGIONS=A,B python pipeline/gate3_segment.py
GATE_DIR=... SEG_OUT=... VOTE_OUT=... VOTE_REGIONS=A,B python pipeline/gate3_vote.py
```

`gate3_segment.py` defaults to 2×2 tiles + full-image detection + 8K fine crops
from `configs/default.yaml`. Override with `SEG_*` env only for debugging.

## Config

- `configs/default.yaml` — paths, Gate2 rules, Gate3 segment/vote/frame-select/pilot.
- `configs/vocab_system_prompt.md` — VLM system prompt v3.0.
- `DECISIONS.md` — decision ledger.
