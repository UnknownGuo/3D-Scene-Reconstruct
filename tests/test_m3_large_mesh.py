import struct
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import mesh_io


def write(p, scheme, n=3):
    head = f"""ply
format {scheme} 1.0
element vertex 3
property float x
property float y
property float z
element face 1
property uchar blue
property float confidence
property list ushort uint vertex_index
property uchar green
property short tag
property uchar red
end_header
""".encode()
    if scheme == "ascii":
        p.write_bytes(head + f"0 0 0\n1 0 0\n0 1 0\n3 .75 {n} 0 1 2 2 -9 1\n".encode())
    else:
        endian = "<" if scheme == "binary_little_endian" else ">"
        p.write_bytes(
            head
            + struct.pack(
                endian + "9fBfH3IBhB",
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                1,
                0,
                3,
                0.75,
                n,
                0,
                1,
                2,
                2,
                -9,
                1,
            )
        )


@pytest.mark.parametrize(
    "scheme", ["ascii", "binary_little_endian", "binary_big_endian"]
)
def test_ordered_face_scalars_mixed_endian(tmp_path, scheme):
    p = tmp_path / "mesh.ply"
    write(p, scheme)
    m = mesh_io.load_mesh(p)
    assert m["faces"].tolist() == [[0, 1, 2]] and m["face_colors"].tolist() == [
        [1, 2, 3]
    ]
    assert m["non_manifold_edges"] == m["degenerate_faces"] == 0
    p.write_bytes(p.read_bytes()[:-2])
    with pytest.raises(ValueError, match="truncated"):
        mesh_io.load_mesh(p)
    write(p, scheme, n=4)
    with pytest.raises(ValueError, match="non-triangular"):
        mesh_io.load_mesh(p)


def test_packed_non_manifold_counts_and_chunked_areas():
    rng = np.random.default_rng(641)
    for count in (1, 2, 3, 4, 500, 10001):
        f = rng.integers(0, 25, size=(count, 3))
        v = rng.normal(size=(25, 3))
        idx = np.concatenate([f[:, [i, (i + 1) % 3]] for i in range(3)])
        _, n = np.unique(np.sort(idx, axis=1), axis=0, return_counts=True)
        assert mesh_io._non_manifold(f, len(v)) == int((n > 2).sum())
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        assert mesh_io._triangle_errors(v, f, 19) == int(
            (np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5 <= 1e-12).sum()
        )
    assert mesh_io._non_manifold(np.array([[0, 1, 2]] * 7), 3) == 3
