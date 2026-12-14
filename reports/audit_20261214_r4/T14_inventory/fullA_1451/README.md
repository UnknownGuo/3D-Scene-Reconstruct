# T14 full A — 1451-frame inventory (Windows 5090)

Host `lab-5090` was reachable this attempt (Tailscale online; OpenSSH cmd.exe).
Read-only inspection of `D:\colmap_fullA\dense_2048`; no PatchMatch, SfM,
fusion or meshing was started.

## Verdict

| item | result |
|---|---|
| reference list | `preflight_photos.csv` 1451 names; sha256 `e32a3b88…` |
| depth files | **1451** geometric (`*.geometric.bin`) |
| normal files | **1451** geometric (`*.normal.bin`) |
| paired / examined | **1451 / 1451**; 0 failed, 0 extra normals |
| empty depth | **0** |
| image size | all **2048 × 1355** |
| channels | depth **1**, normal **3** |
| depth valid min / median | **0.289026 / 0.946943** |
| normal length >0.9 min / median | **1.0 / 1.0** |
| inventory verdict | **PASS** |

Lowest-validity frames (still non-empty):
`0062` 28.90%, `0130` 38.48%, `0127` 38.62%, `0060` 43.24%, `01813_0060` 45.37%.
Full table: `depth_inventory.csv`; chart: `fullA_depth_validity.png`.

## PatchMatch natural end

`patchmatch_full.status`: start 2026-12-13 12:15:35, exit **0** at 22:46:05,
exit code file `0`. Log ends with `Elapsed time: 630.466 [minutes]` and
`Writing geometric output for DJI_20260730102330_0319.JPG`. The second
(geometric) pass ran 16:42:40–22:46:03 and wrote 1451 geometric outputs.

**Correction after full-log analysis:** the log contains **two passes**:
photometric 1451 views with `geom_consistency: 0` (12:15–16:43) and geometric
1451 views with `geom_consistency: 1` (16:42–22:46); totals are 0:1451 and
1:1451, `filter_geom_consistency: 1` for 2902 lines. The earlier "the whole run
printed 0" reading was from the first pass only. The geometric second pass did
run with consistency enabled; this is a file/data PASS. The remaining problem
is the **fusion product** timing/provenance, not the geometric depth pass.

## Current fused.ply / meshes are not the final geometric product

- `fused.ply`: 4,383,146,392 B, 162,338,746 points, written **16:58**;
  `fusion.status` 16:45:03–17:02:08, exit 0.
- Geometric pass wrote its first file at **16:42:40** and its last at **22:46:03**.
  Fusion therefore ran while only the first ~2.5 minutes of geometric outputs
  existed; it cannot be a fusion of the complete post-22:46 geometric set.
- `RUN_SUMMARY.md` states the formal fusion was **photometric**
  (`--input_type photometric`), and geometric fusion/Poisson has not been run.
- `meshed-poisson.ply` (50,296 faces) and `meshed-poisson-d10.ply` (231,940
  faces) inherit the same pre-22:46 input.

So: **data inventory PASS, existing fusion product FAIL for geometric reuse.**
A correct `stereo_fusion --input_type geometric` over the completed 1451
geometric maps plus a new Poisson is still required. That is full-A fusion and
was forbidden this round; it needs explicit approval.

## Resources / sources

- COLMAP 3.12.6 Windows CUDA (`D:\Applications\COLMAP-3.12.6\bin\colmap.exe`),
  RTX 5090 32607 MiB, driver 610.88, 127.3 GB RAM.
- Workspace `D:\colmap_fullA\dense_2048`: 7,268 files, **141.9 GB**.
- D: free at check: **404.4 GB**.
- Inputs: `D:\colmap_fullA\photos` (1451), model
  `D:\colmap_fullA\inputs\outA_prior\0`, `patch-match.cfg` 1451 blocks.
- Logs: `patchmatch_full.log` 16.4 MB, `fusion.log` 241 KB, status/exit files.

## Files

- `depth_inventory.csv` — 1451 rows.
- `fusion_manifest.json` — summary above.
- `fullA_depth_validity.png` — histogram.
- `patchmatch_full.status/.exit`, `fusion.status/.exit`, `RUN_SUMMARY.md` —
  provenance.

## Consequence for the eight answers

Full A is no longer "BLOCKED"; the depth/normal **data** is complete and
PASS. The **geometric fusion** is still missing/stale, so "full-A geometric
data fusion-ready?" is: **data ready; product not yet valid**. This does not
change T15/L0-C: the target is still candidate A pending confirmation, and
L0-C is still NOT_RUN.
