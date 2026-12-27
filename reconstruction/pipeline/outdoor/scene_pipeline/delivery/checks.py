"""Numerical QA for the triangles recovered from a saved workspace."""

from collections import Counter

import numpy as np

from .surface import SURFACE_LAYERS, shore_tiles, validate_surface


class SurfaceChecks:
    """Rebuild corner heights from the artifact, independently of the writer's averaging."""

    def __init__(self, surface):
        validate_surface(surface)
        self.surface = surface
        height, width = surface["src"].shape
        self.corners = np.full((height + 1, width + 1), np.nan, "f")
        self.coverage = Counter()
        self.shores = {}
        self.ground = []

    def record_top(self, layer, kind, count, vertices, faces):
        self.coverage[layer] += count
        if kind == "water":
            x, y = np.floor(faces[:, :, :2].mean(1) * 2).astype(int).T
            assert (x >= 0).all() and (y >= 0).all() and (self.surface["w"][y, x] > 0).all()
            expected = self.surface["level"][y, x, None].astype("f")
            assert (faces[:, :, 2] == expected).all(), "water level changed"
            return
        self.ground.append(faces)
        x, y = (vertices[:, :2] * 2).astype(int).T
        assert np.array_equal(vertices[:, :2], np.c_[x, y] * 0.5)
        assert (x >= 0).all() and (y >= 0).all()
        previous = self.corners[y, x]
        assert (np.isnan(previous) | (previous == vertices[:, 2])).all(), (
            "inconsistent land corners"
        )
        self.corners[y, x] = vertices[:, 2]

    def record_shore(self, key, layer, status, count, faces, normals):
        assert key not in self.shores
        assert count == len(faces) > 0 and (normals[:, 2] == 0).all(), "nonvertical shore"
        self.shores[key] = (layer, status, faces)

    def finish(self, count, expected):
        for layer, kind, code, _ in SURFACE_LAYERS:
            cells = self.surface["w" if kind == "water" else "src"]
            assert self.coverage[layer] == int(np.sum(cells == code))
        assert not np.any((self.surface["w"] > 0) & (self.surface["src"] > 0))
        for key, layer, status, faces in shore_tiles(self.surface, self.corners):
            assert key in self.shores, ("missing shore", key)
            actual_layer, actual_status, actual = self.shores.pop(key)
            assert (actual_layer, actual_status) == (layer, status) and np.array_equal(
                actual, faces
            ), ("shore mismatch", key)
        assert not self.shores and count == expected, "extra or missing shore faces"


def ground_sampler(ground, shape):
    """Use both triangles of each grid cell, including Blender's choice of diagonal."""
    faces = np.concatenate(ground)
    height, width = shape
    index = np.floor(faces[:, :, :2].mean(1) * 2).astype(int)
    by_cell = np.full((height, width, 2), -1, "i")
    order = np.lexsort((index[:, 0], index[:, 1]))
    assert len(order) % 2 == 0
    by_cell[tuple(index[order[::2]].T[::-1])] = order.reshape(-1, 2)

    def cast(xy):
        x, y = np.floor(xy * 2).astype("i")
        if y < 0 or x < 0 or y >= height or x >= width:
            return None
        for index in by_cell[y, x]:
            if index < 0:
                continue
            tri = faces[index]
            u, v = np.linalg.solve((tri[1:, :2] - tri[:1, :2]).T, xy - tri[0, :2])
            if min(u, v, 1 - u - v) >= -1e-4:
                return float(tri[0, 2] * (1 - u - v) + tri[1, 2] * u + tri[2, 2] * v)
        return None

    return cast


def check_solid(ob, matrix, vertices, faces, inventory, allowed, failures):
    key, kind, status = ob.name, ob["cls"], ob["source"]
    assert key in inventory and inventory[key]["status"] == status
    assert ob["evidence"] == "inventory.json#" + key
    row = inventory[key]
    refs = set(row["frames"]) | set(row.get("mask_frames", []))
    if not refs <= allowed or (status != "candidate" and len(refs) < 2):
        failures.append([key, "view support", len(refs)])
    if np.any(np.ptp(vertices, axis=0) < 0.001):
        failures.append([key, "flat"])
    if kind == "tree":
        assert ob.pass_index == row["parent_patch"]
        if ob["max_diameter_m"] > 12.001:
            failures.append([key, "crown"])
    if kind == "vehicle":
        expected = np.array(row["R"]) * row.get("template_scale", [1, 1, 1])
        assert np.allclose(matrix[:3, :3], expected, atol=0.00002)
    if kind == "building":
        volume = np.einsum("ij,ij->i", faces[:, 0], np.cross(faces[:, 1], faces[:, 2])).sum() / 6.0
        assert volume > 1
