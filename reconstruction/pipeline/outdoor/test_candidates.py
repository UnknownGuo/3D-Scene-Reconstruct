"""Synthetic roof training samples. No site data or archived geometry required."""

import unittest

import numpy as np
import shapely as sh

from scene_pipeline.candidates import MODES, generate
from scene_pipeline.candidates.topology import incidence, project_roof


def block(xy=((0, 0), (16, 0), (16, 10), (0, 10)), z=5.0):
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    v = np.r_[np.c_[xy, np.zeros(n)], np.c_[xy, np.full(n, z)]]
    tris = sh.get_parts(sh.constrained_delaunay_triangles(sh.Polygon(xy)))
    indices = {tuple(p): i for i, p in enumerate(xy)}
    top = np.array(
        [[indices[tuple(p)] for p in t.exterior.coords[:-1]] for t in sh.orient_polygons(tris)]
    )
    f = [*top[:, ::-1], *(top + n)]
    for a in range(n):
        b = (a + 1) % n
        f.extend([[a, b, b + n], [a, b + n, a + n]])
    return {
        "site": "test",
        "oid": "B",
        "kind": "building",
        "v": v,
        "f": np.asarray(f),
        "mat": np.full(len(f), "concrete"),
        "evidence": np.full(len(f), "inferred"),
        "groups": np.zeros(len(f)),
        "meta": {},
        "prototype": None,
        "transform": np.eye(4),
    }


def grid(width=16, height=10, space=0.4):
    return np.array(
        np.meshgrid(np.arange(0.1, width, space), np.arange(0.1, height, space))
    ).reshape(2, -1)


def proposals(base, cloud, cues=None):
    r = list(generate(base, cloud, {}, cues=cues))
    assert tuple(item[0] for item in r) == MODES
    return {m: (x, e) for m, x, e in r}


class GeometryTest(unittest.TestCase):
    def candidate(self, rows, mode):
        q, reason = rows[mode]
        self.assertIsNotNone(q, reason)
        v, f = q["v"], q["f"]
        self.assertFalse(any(incidence(f, len(v)).values()))
        self.assertTrue(q["meta"]["quality_float32"]["volume_m3"] > 0)
        self.assertTrue(all(str(g) in q["meta"]["group_names"] for g in q["groups"]))
        return q

    def test_plane_competition(self):
        x, y = grid()
        q = block()
        for kind, z in [
            ("deck", np.full(len(x), 6.0)),
            ("shed", 4.0 + 0.15 * y),
            ("gable", 7.0 - 0.4 * abs(y - 5.0)),
            ("hip", 7.0 - np.maximum(0.2 * abs(x - 8.0), 0.35 * abs(y - 5.0))),
        ]:
            with self.subTest(kind=kind):
                points = np.c_[x, y, z]
                cand = self.candidate(proposals(q, points), "planes")
                self.assertEqual(cand["meta"]["fit"]["kind"], kind)
                np.testing.assert_allclose(project_roof(cand, points)[0], z, atol=0.001)
        np.testing.assert_array_equal(q["v"], block()["v"])

    def test_intersecting_wings(self):
        x, y = grid(20, 6, 0.2)
        z = 8.0 - 0.44 * np.maximum(np.minimum(abs(x - 5.0), abs(x - 15.0)), abs(y - 3.0))
        cloud = np.c_[x, y, z]
        q = block(((0, 0), (20, 0), (20, 6), (0, 6)))
        cand = self.candidate(proposals(q, cloud), "compound_hip")
        self.assertEqual(len(cand["meta"]["fit"]["wings"]), 2)
        np.testing.assert_allclose(project_roof(cand, cloud)[0], z, atol=0.001)

    def test_refit(self):
        x, y = grid()
        base = block()
        base["evidence"][0] = "unknown"
        rows = proposals(base, np.c_[x, y, x * 0 + 5.4])
        self.assertEqual(rows["plates"][0]["evidence"][0], "unknown")
        self.candidate(rows, "plates")
        self.candidate(rows, "refit")

    def test_stepped(self):
        x, y = grid(space=0.25)
        base = block(((0, 0), (2, 0), (16, 0), (16, 10), (2, 10), (0, 10)))
        points = np.c_[x, y, np.where(x < 2, 3.0, 6.0)]
        cand = self.candidate(proposals(base, points), "terrace")
        np.testing.assert_allclose(project_roof(cand, points)[0], points[:, 2], atol=0.001)

    def test_repeated(self):
        x, y = grid(25, 22, 0.25)
        z = np.sqrt(9.0 - ((y % 4) - 2) ** 2) + 4.0
        pts = np.c_[x, y, z]
        q = block(((0, 0), (25, 0), (25, 22), (0, 22)))
        rows = proposals(q, pts)
        self.candidate(rows, "parallel")
        c = self.candidate(rows, "cylinder")
        self.assertLess(c["meta"]["fit"]["sagitta_limit"], 0.001)

    def test_relief(self):
        x, y = grid(space=0.2)
        edge = np.minimum.reduce((x, 16 - x, y, 10 - y))
        room = (x > 5) & (x < 9) & (y > 3) & (y < 7)
        for kind, z in [
            ("roof_house", np.where(room, 6.2, 5.0)),
            ("parapet", np.where(edge < 0.5, 5.0, 4.2)),
        ]:
            with self.subTest(kind=kind):
                pts = np.c_[x, y, z]
                normals = np.zeros_like(pts)
                normals[:, 2] = 1
                rows = proposals(block(), pts, (pts, normals))
                cand = self.candidate(rows, "relief")
                self.assertEqual(cand["meta"]["fit"]["interventions"][0]["kind"], kind)

    def test_missing_evidence(self):
        for cloud in (np.empty((0, 3)), np.full((20, 3), np.nan)):
            rows = proposals(block(), cloud)
            self.assertTrue(all(q is None and why for q, why in rows.values()))


def stack_blocks(*blocks):
    first = blocks[0]
    offsets = np.cumsum([0] + [len(q["v"]) for q in blocks[:-1]])
    f = np.vstack([q["f"] + offset for q, offset in zip(blocks, offsets)])
    return dict(
        first,
        v=np.vstack([q["v"] for q in blocks]),
        f=f,
        mat=np.concatenate([q["mat"] for q in blocks]),
        groups=np.zeros(len(f)),
        evidence=np.concatenate([q["evidence"] for q in blocks]),
    )


class ContactTest(unittest.TestCase):
    candidate = GeometryTest.candidate

    def test_touching_tier(self):
        q = block()
        extra = block(((3, 3), (7, 3), (7, 7), (3, 7)), 1.0)
        extra["v"][:, 2] += 5.0
        extra["mat"][:] = "brick"
        q = stack_blocks(q, extra)
        q["transform"][:3, 3] = [100, 200, 10]
        x, y = grid()
        z = np.where((x >= 3) & (x <= 7) & (y >= 3) & (y <= 7), 6.2, 5.2)
        rows = proposals(q, np.c_[x, y, z])
        cand = self.candidate(rows, "plates")
        self.assertEqual(cand["meta"]["weld"]["before"], 2)
        self.assertEqual(cand["meta"]["weld"]["float32"]["difference_m3"], 0.0)
        self.assertEqual(set(cand["mat"]), {"brick", "concrete"})
        self.assertEqual(len(q["f"]), 24)
        np.testing.assert_array_equal(cand["transform"], q["transform"])

    def test_gap_and_overlap_are_not_contact(self):
        for h in (4.9, 5.1):
            extra = block(((3, 3), (7, 3), (7, 7), (3, 7)), 1.0)
            extra["v"][:, 2] += h
            x, y = grid()
            rows = proposals(stack_blocks(block(), extra), np.c_[x, y, x * 0 + 5.2])
            self.assertTrue(all(q is None and why for q, why in rows.values()))

    def test_supported_overhang(self):
        slab = block(z=1.0)
        slab["v"][:, 2] += 4.0
        wall = block(((0, 0), (9, 0), (9, 10), (0, 10)), 4.0)
        pier = block(((13, 3), (14, 3), (14, 4), (13, 4)), 4.0)
        source = stack_blocks(slab, wall, pier)
        x, y = grid()
        q = self.candidate(proposals(source, np.c_[x, y, x * 0 + 5.2]), "planes")
        result = q["meta"]["fit"]["clearance"]
        for precision in ("float32", "float64"):
            self.assertEqual(result[precision]["components"], [2] * 15)
            self.assertEqual(result[precision]["max_delta_m2"], 0.0)
