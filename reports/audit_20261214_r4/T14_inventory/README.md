# T14 depth/normal inventory (R4)

## Verdict

| item | status |
|---|---|
| Windows 5090 / full-A 1451 files | **PASS** — 1451/1451 geometric depth+normal, 0 empty, all 2048x1355, normals unit; see `fullA_1451/` |
| local target50_2048 | **PASS** — 50/50 paired, depth valid median 19.36%, normal length >0.9 at 100% of valid-depth pixels |
| local colmap80_2048 | **PASS** — 80/80 paired, depth valid median 12.86%, normal length >0.9 at 100% |
| local cluster_0859_2048 | **FAIL** — 47 pairs exist but **20 depth maps have no positive pixel**; not reusable |
| full-A existing fusion | **FAIL for geometric reuse** — `fused.ply` written 16:58, geometric pass ended 22:46; not a fusion of the completed geometric maps. `RUN_SUMMARY.md` says photometric. |
| PatchMatch end logs (local 50/80) | **NOT PRESERVED** — only depth/normal outputs remain; natural completion cannot be proven from logs |
| PatchMatch restart | **NOT RUN** — forbidden this round |

The previous "normal efficiency 8.8–10.1%" conclusion is **withdrawn**.  COLMAP
3.12 stores normal maps channel-planar (`c,h,w`), not interleaved.  After
correct decoding, normals at valid-depth pixels are finite and have length 1
within 0.001.  Length is only a data-consistency check; it does not prove
orientation, surface accuracy or fusion quality.

## Method

`scratch/r2/t14_inventory.py` (Codex-fixed, used unchanged) reads
`<w>&<h>&<c>&` + float32, decodes `reshape(c,h,w).transpose(1,2,0)`, checks:

- depth 1 channel, normal 3 channels, same width/height;
- file size and parse offset;
- finite values and positive depth fraction;
- empty depth maps listed separately;
- normal finite and length at valid-depth pixels;
- reference list vs file set (both directions), missing/unreadable/size mismatch;
- undistorted image size equals depth size.

Reference lists: `target_images.txt` (50), `colmap80_images.txt` (80),
`cluster_0859_images.txt` (47).  Full-A reference list must be the frozen 1451
names; the workspace sparse model has 1451 images and cannot substitute for an
independent reference list.

## Numbers

| workspace | expected | paired | examined | empty depth | depth valid min / median | normal len>0.9 median | verdict |
|---|---:|---:|---:|---:|---|---:|---|
| target50_2048 | 50 | 50 | 50 | 0 | 0.0234 / 0.1936 | 1.000 | PASS |
| colmap80_2048 | 80 | 80 | 80 | 0 | 0.000067 / 0.1286 | 1.000 | PASS |
| cluster_0859_2048 | 47 | 47 | 47 | **20** | 0.000007 / 0.0025 | 1.000 (27 usable) | FAIL |
| fullA_1451 (Windows) | 1451 | 1451 | 1451 | **0** | 0.2890 / 0.9469 | 1.000 | **PASS** |

`cluster_0859` reproduces the "file exists but data is empty" trap: header and
pair checks alone would pass; the usable-fraction check catches it.

## Charts and files

- `T14_depth_validity.png` — sorted valid-depth fraction per workspace.
- `T14_normals.png` — normal length and `|n|>0.9` fraction distributions.
- `T14_summary.json` — machine summary.
- `target50_2048/depth_inventory.csv`, `colmap80_2048/...`, `cluster_0859_2048/...`
- `*/fusion_manifest.json` — anomalies and reference SHA-256.

## Full A detail and what remains

Full A was re-inventoried on the online 5090 with the fixed decoder.  Details
and provenance are in `fullA_1451/README.md`; the short version:

- 1451/1451 pairs, 0 empty depth, all 2048x1355, depth 1ch / normal 3ch.
- PatchMatch exit 0 at 22:46 after 630.5 min, 1451/1451 geometric outputs.
- **Caveat:** the run log prints `geom_consistency: 0` despite requesting 1;
  the "geometric" files are complete but not consistency-filtered as requested.
- **`fused.ply` is stale:** written 16:58, while the geometric pass ran
  16:42–22:46; it cannot be the final geometric fusion.  `RUN_SUMMARY.md`
  states the formal fusion was photometric.
- `meshed-poisson*.ply` inherit that stale input.

Remaining, but **not allowed this round** (full-A fusion is forbidden):
one `stereo_fusion --input_type geometric` over the completed 1451 maps, then
Poisson.  Until that run, the data is PASS but the fusion product is not
reusable for per-face voting.
