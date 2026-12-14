from pathlib import Path
import importlib.util
import subprocess
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a5_log_summary", ROOT / "scratch/r5/a5_log_summary.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def test_checked_runner_negative_cases(tmp_path):
    helper = ROOT / "scratch/r5/checked_run.sh"
    (tmp_path / "exists").write_text("stale")
    script = f'''source "{helper}"
set +e
run_checked stale "{tmp_path}/exists" bash -c 'echo old > "$1"' _ "{tmp_path}/exists"; a=$?
run_checked bad "{tmp_path}/bad" bash -c 'exit 7'; b=$?
printf "%s %s\\n" "$a" "$b"
'''
    p = subprocess.run(["bash", "-c", script], text=True, capture_output=True)
    assert p.returncode == 0 and p.stdout.strip().endswith("20 7")

def test_runners_have_guards():
    helper = (ROOT / "scratch/r4/run_dense_checked.sh").read_text()
    assert "set -Eeuo pipefail" in helper and '[[ ! -e "$W" ]]' in helper
    assert "selected" in helper and "trap 'rc=$?" in helper
    for name in ("run_roof15.sh", "run_roofsouth25.sh"):
        assert "run_dense_checked.sh" in (ROOT / "scratch/r4" / name).read_text()

def test_log_parser_negative_cases(tmp_path):
    p = tmp_path / "log"; p.write_text("I20261214 12:00:00.000000 geom_consistency: 0\nI20261214 12:01:00.000000 filter_geom_consistency: 1\nI20261214 12:02:00.000000 Writing geometric output\nWriting photometric output\nW20261214 12:03:00.000000 warning\n")
    r = mod.parse(str(p))
    assert r["geom_consistency_values"] == {"0": 1} and r["filter_values"] == {"1": 1}
    assert r["warnings"] == 1 and r["first_geometric_write"] == "20261214 12:02:00"
    assert r["last_geometric_write"] == "20261214 12:02:00"
    assert r["geometric_writes_without_timestamp"] == 0
    p.write_text(p.read_text() + "Writing geometric output\n")
    r2 = mod.parse(str(p))
    assert r2["first_geometric_write"] == "20261214 12:02:00"
    assert r2["last_geometric_write"] is None
    assert r2["geometric_writes_without_timestamp"] == 1
    q = tmp_path / "untimed"; q.write_text("Writing geometric output\n")
    r3 = mod.parse(str(q))
    assert r3["first_geometric_write"] is None and r3["last_geometric_write"] is None
    assert r3["geometric_writes_without_timestamp"] == 1


def _fake_setup(tmp_path, monkeypatch, fail_stage=None, empty_fusion=False):
    import os
    import sys
    monkeypatch.setenv("R5_PYTHON", sys.executable)
    monkeypatch.delenv("R5_COLMAP_ENV", raising=False)
    root = tmp_path / "repo"
    (root / "scratch/r4").mkdir(parents=True)
    (root / "pipeline").mkdir()
    (root / "pipeline/mesh_io.py").write_bytes((ROOT / "pipeline/mesh_io.py").read_bytes())
    (root / "reports/audit_20261214_r4/T15_geometry_diagnosis").mkdir(parents=True)
    (root / "runs/r5").mkdir(parents=True)
    for n in ("run_dense_checked.sh", "run_roof15.sh"):
        (root / "scratch/r4" / n).write_bytes((ROOT / "scratch/r4" / n).read_bytes())
    (root / "scratch/r4/run_roof15.sh").chmod(0o755)
    (root / "scratch/r4/run_dense_checked.sh").chmod(0o755)
    a, model, w = tmp_path / "photos", tmp_path / "model", root / "runs/r5/work"
    a.mkdir(); model.mkdir()
    (a / "a.jpg").write_bytes(b"photo")
    (a / "b.jpg").write_bytes(b"photo")
    lp = root / "reports/audit_20261214_r4/T15_geometry_diagnosis/roof15_images.txt"
    lp.write_text("a.jpg\nb.jpg\n")
    bindir = tmp_path / "bin"; bindir.mkdir()
    fake = bindir / "colmap"
    fake.write_text('''#!/usr/bin/env python3
import os, pathlib, sys
args=sys.argv[1:]; stage=args[0]; W=pathlib.Path(args[args.index("--output_path")+1] if "--output_path" in args else args[args.index("--workspace_path")+1])
if stage == os.getenv("FAKE_FAIL_STAGE"): sys.exit(7)
if stage == "image_undistorter":
 (W/"sparse").mkdir(parents=True); (W/"images").mkdir(); (W/"stereo").mkdir()
 for n in ("a.jpg","b.jpg"): (W/"images"/n).write_bytes(b"undistorted")
 for n in ("images.bin","cameras.bin"): (W/"sparse"/n).write_bytes(b"ok")
 (W/"stereo/patch-match.cfg").write_text("undistorter-default")
elif stage == "patch_match_stereo":
 for n in ("a.jpg","b.jpg"):
  for d in ("depth_maps","normal_maps"):
   p=W/"stereo"/d/(n+".geometric.bin"); p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b"map")
elif stage == "stereo_fusion":
 out=pathlib.Path(args[args.index("--output_path")+1])
 n=0 if os.getenv("FAKE_EMPTY_FUSION") else 1
 data="" if os.getenv("FAKE_HEADER_ONLY") else "1 2 3\\n"
 out.write_text(f"ply\\nformat ascii 1.0\\nelement vertex {n}\\nproperty float x\\nproperty float y\\nproperty float z\\nend_header\\n"+data)
elif stage == "poisson_mesher":
 pathlib.Path(args[args.index("--output_path")+1]).write_text("ply\\nformat ascii 1.0\\nelement vertex 3\\nproperty float x\\nproperty float y\\nproperty float z\\nelement face 1\\nproperty list uchar int vertex_indices\\nend_header\\n0 0 0\\n1 0 0\\n0 1 0\\n3 0 1 2\\n")
''')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("R5_A", str(a)); monkeypatch.setenv("R5_S", str(model)); monkeypatch.setenv("R5_W", str(w)); monkeypatch.setenv("R5_LIST", str(lp)); monkeypatch.setenv("R5_LOG", str(tmp_path / "run.log"))
    if fail_stage: monkeypatch.setenv("FAKE_FAIL_STAGE", fail_stage)
    if empty_fusion: monkeypatch.setenv("FAKE_EMPTY_FUSION", "1")
    return root, w


def test_fake_colmap_runner_success_and_overwrites_undistorter_cfg(tmp_path, monkeypatch):
    root, w = _fake_setup(tmp_path, monkeypatch)
    p = subprocess.run([str(root / "scratch/r4/run_roof15.sh")], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (w / "sparse/images.bin").exists()
    assert (w / "stereo/patch-match.cfg").read_text() == "a.jpg\nb.jpg\nb.jpg\na.jpg\n"
    assert (w / "stereo/fusion.cfg").read_text() == "a.jpg\nb.jpg\n"
    assert (w / "meshed-roof15.ply").stat().st_size > 0
    log = (tmp_path / "run.log").read_text()
    assert "COMMAND start=" in log and "argv=colmap image_undistorter" in log
    assert "name=stereo_fusion exit=0" in log


def test_fake_colmap_runner_stops_on_patch_failure_and_stale_workspace(tmp_path, monkeypatch):
    root, w = _fake_setup(tmp_path, monkeypatch, fail_stage="patch_match_stereo")
    p = subprocess.run([str(root / "scratch/r4/run_roof15.sh")], capture_output=True, text=True)
    assert p.returncode == 7
    assert "name=patch_match_stereo exit=7" in p.stdout
    assert not (w / "fused.ply").exists()
    monkeypatch.delenv("FAKE_FAIL_STAGE")
    p2 = subprocess.run([str(root / "scratch/r4/run_roof15.sh")], capture_output=True, text=True)
    assert p2.returncode == 20


def test_fake_colmap_runner_rejects_zero_vertex_fusion(tmp_path, monkeypatch):
    root, w = _fake_setup(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_EMPTY_FUSION", "1")
    p = subprocess.run([str(root / "scratch/r4/run_roof15.sh")], capture_output=True, text=True)
    assert p.returncode != 0 and "zero/unknown vertices" in p.stdout
    assert not (w / "meshed-roof15.ply").exists()


def test_duplicate_list_rejected_before_workspace(tmp_path, monkeypatch):
    root, w = _fake_setup(tmp_path, monkeypatch)
    lp = root / "reports/audit_20261214_r4/T15_geometry_diagnosis/roof15_images.txt"
    lp.write_text("a.jpg\na.jpg\n")
    p = subprocess.run([str(root / "scratch/r4/run_roof15.sh")], capture_output=True, text=True)
    assert p.returncode == 21 and "DUPLICATE" in p.stdout
    assert not w.exists()


def test_missing_colmap_dependency_preflight(tmp_path, monkeypatch):
    root, w = _fake_setup(tmp_path, monkeypatch)
    import shutil
    tools = tmp_path / "no-colmap"
    tools.mkdir()
    for name in ("bash", "dirname", "mkdir", "date", "tee"):
        (tools / name).symlink_to(shutil.which(name))
    monkeypatch.setenv("PATH", str(tools))
    p = subprocess.run(["/bin/bash", str(root / "scratch/r4/run_roof15.sh")], capture_output=True, text=True)
    assert p.returncode == 127 and "MISSING colmap" in p.stdout
    assert not w.exists()


def test_header_only_ply_rejected(tmp_path, monkeypatch):
    root, w = _fake_setup(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_HEADER_ONLY", "1")
    p = subprocess.run([str(root / "scratch/r4/run_roof15.sh")], capture_output=True, text=True)
    assert p.returncode != 0 and "header only/no vertex payload" in p.stdout
    assert not (w / "meshed-roof15.ply").exists()


def test_pil_rejects_truncated_pixels_with_valid_header(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image
    spec = importlib.util.spec_from_file_location("inventory", ROOT / "scratch/r2/t14_inventory.py")
    inv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inv)
    monkeypatch.setattr(inv, "cv2", None)
    (tmp_path / "images").mkdir()
    photo = tmp_path / "images/frame.jpg"
    Image.new("RGB", (100, 100)).save(photo)
    for name, channels in (("depth_maps", 1), ("normal_maps", 3)):
        folder = tmp_path / "stereo" / name
        folder.mkdir(parents=True)
        data = np.zeros((channels, 100, 100), dtype="<f4")
        data[0] = 1
        (folder / "frame.jpg.geometric.bin").write_bytes(f"100&100&{channels}&".encode() + data.tobytes())
    assert inv.inventory(tmp_path, tmp_path / "valid")["verdict"] == "PASS"
    photo.write_bytes(photo.read_bytes()[:-48])
    with Image.open(photo) as im:
        assert im.size == (100, 100)
    result = inv.inventory(tmp_path, tmp_path / "truncated")
    assert result["verdict"] == "FAIL" and result["failed"] == 1
    assert "truncated" in str(result["anomalies"]).lower()
