# Regression — R4

Baseline `393177c`; no `pipeline/` code changed this round (diagnosis scripts
live in `scratch/r4/` only).

| command | result |
|---|---|
| `python -m pytest tests/ -q` | **106 passed in 14.57 s** |
| `python -m pytest tests/test_v4.py -q` | **12 passed in 0.24 s** |

Environment: `/home/guo/data/rt_venvs/gt_seg/bin/python` 3.12.3, numpy 2.5.4,
torch 2.5.1+cu121, open3d 0.20.0, COLMAP 3.12.6 CUDA, RTX 3060 12 GB.

No acceptance threshold was changed.  No test was skipped or xfailed.

Commit on Mac: recorded in the commit message `test(audit): add R4 real
geometry diagnosis report`; push is Mac-only.  Lab worktree remains at
`393177c` plus untracked `scratch/r4/` and `runs/r4/`.
