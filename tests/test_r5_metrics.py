import importlib.util
import copy
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a4_metrics", ROOT / "scratch/r5/a4_metrics.py")
metrics = importlib.util.module_from_spec(spec); spec.loader.exec_module(metrics)
manifest = __import__('json').loads((ROOT / 'scratch/r5/input_digests.json').read_text())

def test_rejects_target50_mixed_case():
    case = copy.deepcopy(metrics.CASES['fullA_mesh_vs_fullA_cloud'])
    case['cloud'] = '/tmp/target50_cloud.ply'
    with pytest.raises(ValueError, match='target50'):
        metrics.validate_case('bad', case, manifest)

def test_rejects_roi_and_pad_drift():
    case = copy.deepcopy(metrics.CASES['fullA_mesh_vs_fullA_cloud'])
    case['pad_m'] = 5.0
    with pytest.raises(ValueError, match='ROI/pad'):
        metrics.validate_case('bad', case, manifest)

def test_rejects_input_type_mismatch():
    case = copy.deepcopy(metrics.CASES['fullA_mesh_vs_fullA_cloud'])
    case['input_type'] = 'target50'
    with pytest.raises(ValueError, match='unsupported input_type'):
        metrics.validate_case('bad', case, manifest)

def test_rejects_missing_digest_binding():
    with pytest.raises(ValueError, match='digest binding missing'):
        metrics.validate_case('bad', metrics.CASES['fullA_mesh_vs_fullA_cloud'], {})

def test_rejects_case_asset_path_drift():
    case = copy.deepcopy(metrics.CASES['fullA_mesh_vs_fullA_cloud'])
    case['model_coordinate_reference'] = '/tmp/other_model'
    with pytest.raises(ValueError, match='model_coordinate_reference binding mismatch'):
        metrics.validate_case('fullA_mesh_vs_fullA_cloud', case, manifest)

def isolated_geometry(fn):
    # Keep Open3D out of the pipeline import tests' interpreter.
    import functools
    import subprocess
    import sys
    @functools.wraps(fn)
    def wrapper(tmp_path):
        code = ("import runpy,sys; from pathlib import Path; "
                "runpy.run_path(sys.argv[1])[sys.argv[2]].__wrapped__(Path(sys.argv[3]))")
        subprocess.run([sys.executable, "-c", code, __file__, fn.__name__, str(tmp_path)], check=True)
    return wrapper


@isolated_geometry
def test_invalid_faces_are_removed_and_counted(tmp_path):
    import numpy as np
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector([[0,0,0],[1,0,0],[0,1,0],[2,0,0]]),
        o3d.utility.Vector3iVector([[0,1,2],[0,1,3]]))
    path = tmp_path / 'mesh.ply'
    assert o3d.io.write_triangle_mesh(str(path), mesh)
    vertices, faces, diag = metrics.load_ply(str(path))
    assert len(faces) == 1
    assert diag['invalid_or_degenerate_faces_removed'] == 1
    assert diag['diagnostic_only']


def test_full_binding_checks_bytes_not_just_names(tmp_path):
    import hashlib
    name = "fullA_mesh_vs_fullA_cloud"
    case = copy.deepcopy(metrics.CASES[name])
    case["model_coordinate_reference"] = str(tmp_path)
    for key in ("mesh", "cloud"):
        case[key] = str(tmp_path / (key + ".ply"))
        Path(case[key]).write_bytes(key.encode())
    parts = ("cameras.bin", "images.bin", "points3D.bin")
    for q in parts:
        (tmp_path / q).write_bytes(q.encode())
    h = lambda key: hashlib.sha256(key.encode()).hexdigest()
    digest = {"mesh": h("mesh"), "cloud": h("cloud"), "model": {q:h(q) for q in parts}}
    frozen = {name: {**case, "sha256": digest}}
    metrics.validate_case(name, case, frozen)
    with pytest.raises(ValueError, match="input_type binding mismatch"):
        metrics.validate_case(name, {**case, "input_type":"roofsouth25_geometric_cloud"}, frozen)
    (tmp_path / "images.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="model digest mismatch"):
        metrics.validate_case(name, case, frozen)
    Path(case["cloud"]).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="cloud digest mismatch"):
        metrics.validate_case(name, case, frozen)


@isolated_geometry
def test_band_counterexamples(tmp_path):
    import numpy as np
    import open3d as o3d
    # Ground, terrace, high slab, duplicated high slab, neighbour in 2 m buffer.
    v = np.array([[x+dx, 335+dy, z] for x,z in [(0,-108),(0,-60),(0,-27),(18,-27)]
                  for dx,dy in [(0,0),(1,0),(0,1)]], float)
    f = np.array([[0,1,2],[3,4,5],[6,7,8],[6,7,8],[9,10,11]])
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),
                                          o3d.utility.Vector3iVector(f))
    path = tmp_path / "bands.ply"
    assert o3d.io.write_triangle_mesh(str(path), m)
    v, f, diag = metrics.load_ply(str(path))
    assert diag["duplicate_faces_removed"] == 1
    f, c = metrics.faces_in_pad(v, f)
    area, _, bands = metrics.horizontal_candidates(v, f, c)
    assert [area[mask].sum() for mask in bands.values()] == [0.5, 0.5, 1.0]
    # A height threshold still admits a neighbour. Top-band area is not roof area.
    assert any(c[bands["top_z_gt_-32"],0] > metrics.X1)
