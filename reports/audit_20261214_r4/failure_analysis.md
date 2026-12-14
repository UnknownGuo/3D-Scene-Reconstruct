# Failure analysis — target building geometry

## 1. What fails, in order

| layer | verdict | evidence |
|---|---|---|
| C1 SfM / poses | healthy | 101 views, 12/12 azimuth sectors, 1.18 px mean reprojection, 11,615 sparse points in ROI |
| C2 geometric depth | **first failure** | roof: 0% of surface cells have ≥3 valid views (121 views tested); west 1.9%; north 20.5%; south 40.5% |
| C3 fused cloud | fails by inheritance | target50 7,407 points in ROI with 0 roof; colmap80 132,467 points, south-biased, 0 north/roof |
| C4 mesh | fails by inheritance | target50 Poisson 1,315 m² / 8 components; fullA mesh 576 faces and 6.1 m from the cloud |
| C5 ROI / crop | not the first cause | ROI is a full-height box with 5 m buffer; C2 samples the same box directly from depth maps |
| semantic vote | not reached | no reliable carrier; L0-C new NOT_RUN |

## 2. Hypotheses tested

### H1 "g995 is global index 995"

**Rejected.** The manifest has four 0995 images; index 995 is
`DJI_...085941_0996.JPG` (val).  The seed is index 994
(`DJI_...085940_0995.JPG`).  The 50-frame table's `0995` is index 1993.  This
name collision is a root cause of the old target being a mesh centroid rather
than a building point.

### H2 "the old point is on the target building"

**Rejected.** The old point is the 80-frame mesh centroid.  At the seed image,
the surface behind the pixel is 105.3 m away while the point is 147.5 m; the
back-projected surface is the south facade at `(-11.7, 329.6, -50.8)`.  In the
near-nadir 0729 the point projects onto the playground.  It floats above the
courtyard; nearest mesh surface 22.1 m.

### H3 "SfM or coordinate transform is wrong"

**Rejected as first cause.** 1451 cameras project the ROI; 101 views from 12
sectors contain the building; sparse reprojection P50 1.18 px.  The
COLMAP→local transform is an exact rigid fit (1.042° about z, t=(272.078,
−248.424, 0.004) m, 1451 cameras, residual 2.6e-13 m).  This is internal
consistency, not absolute accuracy, but it rules out a gross frame error.

### H4 "the depth maps are fine; the mesh/poisson is the problem"

**Rejected.** C2 samples depth maps directly on building surfaces, before
fusion or meshing.  The roof has no ≥3-view cell; fusion and mesh inherit it.

### H5 "more view diversity will fix it"

**Partially rejected.** target50 (multi-side) has 7,407 points in ROI and no
roof; colmap80 (south-biased) has 132k points but only south facade.  Diversity
alone does not create roof depth; per-view depth coverage is the limiter.

### H6 "2048 resolution is the cause; run 4096"

**Rejected as the first cause by the controlled 2048 test.**  Fifteen
roof-visible frames at **2048** raise roof ≥3-view coverage from 0% to 26.0%,
produce 69,144 roof-band fused points and 684 m² of roof mesh.  Resolution was
not what blocked the roof; frame/source selection was.  The same set loses the
south facade, so the carrier needs a union of roof-visible and south-visible
frames — still at 2048.  A 4096 run is not justified before that union test.

## 3. Why the roof is hard here (competing explanations)

1. **Source-view configuration**: the roof is seen by only 12/1451 frames, and
   many of them are close/oblique.  PatchMatch's default source selection may
   not pair them well; the roof15 run tests this.
2. **Texture/geometry**: a flat roof with parapet/equipment and a repetitive
   slab facade is a hard photometric-matching target at 2048.
3. **Occlusion/grazing angle**: roof-visible frames are at 60–65 m distance and
   include the facade; the roof plane may be at a grazing angle in the depth
   maps.
4. **PatchMatch parameters**: window size, geom consistency, max image size;
   not changed in the baseline.
5. **Resolution**: possible, but not the first evidence-backed cause.

## 4. What changed the conclusion

- roof15 at 2048 recovered roof depth (≥3-view cells 0% → 26.0%) and roof
  geometry (0 → 69,144 roof-band points, 684 m² roof mesh) → **view/source
  selection was the main issue; 2048 is sufficient; no 4096 needed yet**.
- It also lost the south facade (≥3-view 40.5% → 1.2%), so the next test is a
  **union of roof-visible + south-visible frames at 2048** (25 frames,
  `roofsouth25_2048`).  If the union covers roof + south + north, build the
  carrier and run L0-C; if it still fails, test 4096 on the same fixed frame
  set to isolate resolution.

## 5. Post-full-A update (5090 online)

After the 5090 came online, the same C2 method on the 1451 full-A geometric
depth maps passes: roof 65.8% ≥3-view, south 54.4%, north 43.3%, west 49.5%,
east 50.2%.  The full-A photometric cloud also has 3.54M points in the ROI and
423k in the roof band; a local ROI Poisson is continuous (4.29M faces, main
component 99%, roof-top 644 m², distance P50 0.05 m).

Therefore the "C2 first failure" conclusion is **scale-specific**: it is a
failure of the 50/80-frame subset selection, not of the full-A 2048 data.  The
remaining blocker is C3 provenance — no full-A geometric fusion exists over the
completed maps; the current `fused.ply` is photometric/pre-completion.  This
supersedes H4/H6 for full A while keeping the subset conclusion.

## 6. What is not claimed

- No claim that the target building is "unreconstructable" in general.
- No claim that COLMAP is broken; C1 is healthy.
- No claim that 4096 will fix it; no 4096 was run.
- No L0-C pass; the old five-frame result is not the target building.
