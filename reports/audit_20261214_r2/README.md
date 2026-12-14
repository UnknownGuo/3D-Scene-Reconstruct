# audit_20261214_r2 — T01–T15 re-verification

Reviewed baseline: `c29302f2b9d79be28b4bb7cc8ac16bf9271c042c`
Implementation: `906638d` (pipeline/config), `7412670` (tests/evidence)
Status date: 2026-12-14

## Files

- `status.csv` — R01–R13, T13, T14, T15 status, evidence and next step.
- `attempts.md` — failure record, diagnosis and commands.
- `run_meta.json` — hosts, code, inputs, hashes, runs, resources.
- `L0_acceptance.md` — L0-A/B/C/D results; complete L0 not passed.
- `T14_report.md` — depth/normal inventory; full A blocked on the offline 5090.
- `T15_report.md` — target point lands on the blue playground; geometry judgment paused.
- `handoff.md` — changes, reused artifacts, rollback, T16 gate.
- `frozen/frames.csv` — 1451-frame frozen selection (1175/136/140).
- `frozen/l0c_target50_frames.csv` — five real train frames used by L0-C.
- `evidence/` — readback ledger, overlays, target geometry, T14 CSVs/manifests.

## Summary

- 89 pytest tests pass (52 at baseline); all new tests were written against the
  reviewed defects before the fixes.
- Synthetic L0-A/B passes; L0-C real sample executed but roof/category agreement
  fails; L0-D historical 30+4 not run.
- T14 full A is BLOCKED (Windows 5090 offline); local subsets show depth files
  present but normal maps only 8.8–10.1% usable.
- T15 FAIL: the old target is a void above the playground, not a building point;
  no independent reference, no local 2048/4096 rerun.
- T16 remains blocked.
