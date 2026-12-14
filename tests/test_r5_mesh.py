import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mesh_repair", ROOT / "scratch/r5/mesh_repair.py")
mesh_repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mesh_repair)


def test_candidate_mapping_excludes_bad_face_and_compacts_indices():
    vertices = np.array([
        [0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
        [2., 0., 0.], [2., 1., 0.], [3., 1., 0.],
        [np.nan, np.nan, np.nan],
    ])
    faces = np.array([[0, 1, 2], [1, 3, 4], [3, 4, 5], [0, 1, 6]])
    bad_vertices, excluded, degenerate, source_faces, source_vertices, candidate_faces = (
        mesh_repair.build_candidate(vertices, faces)
    )
    assert bad_vertices.tolist() == [6]
    assert excluded.tolist() == [3]
    assert degenerate.tolist() == []
    assert source_faces.tolist() == [0, 1, 2]
    assert source_vertices.tolist() == [0, 1, 2, 3, 4, 5]
    assert candidate_faces.tolist() == [[0, 1, 2], [1, 3, 4], [3, 4, 5]]


def test_rejects_invalid_indices_and_empty_candidate():
    import pytest
    v = np.eye(3)
    for f in (np.array([[0, 1, -1]]), np.array([[0, 1, 3]]),
              np.empty((0, 3), dtype=int), np.array([[1, 1, 0]])):
        with pytest.raises(ValueError):
            mesh_repair.build_candidate(v, f)


def test_drop_degenerate_face_with_noncontiguous_indices():
    v = np.array([[0,0,0], [0,0,1], [1,0,0], [0,1,0]], float)
    _, dropped, deg, fi, vi, f = mesh_repair.build_candidate(v, np.array([[0,0,1],[0,2,3]]))
    assert dropped.tolist() == deg.tolist() == [0]
    assert fi.tolist() == [1] and vi.tolist() == [0,2,3] and f.tolist() == [[0,1,2]]
