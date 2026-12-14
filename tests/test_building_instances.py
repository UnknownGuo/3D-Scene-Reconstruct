"""Synthetic-instance tests for pipeline/building_instances.py (Step 5).

Scene (terra_local-like frame, ground z=0, shared-vertex dedup so adjacency
is real):
  - ground plane (label 2)
  - box A x[0,12]  y[0,12] z[0,20]  label 1 observed
  - box B x[40,52] y[0,12] z[0,20]  label 1 observed
  - full-width bridge sliver x[12,40] y[0,12] z[20,21.5] label 1 inferred
    (shares roof-edge vertices with both boxes; roof-like, no walls)
  - canopy cube label 3 touching nothing (must stay unclaimed)
  - fake-canopy pyramid label 1 floating at 11..17 m (roof-like slopes,
    zero wall fraction -> must be rejected by the wall gate)
  - car box label 7
"""
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import building_instances as bi  # noqa: E402
import mesh_io                     # noqa: E402


class MB:
    """Shared-vertex mesh builder."""

    def __init__(self):
        self.verts = []
        self.dedup = {}

    def _v(self, x, y, z):
        k = (round(float(x), 6), round(float(y), 6), round(float(z), 6))
        if k not in self.dedup:
            self.dedup[k] = len(self.verts)
            self.verts.append([x, y, z])
        return self.dedup[k]

    def box(self, x0, x1, y0, y1, z0, z1):
        p = lambda x, y, z: self._v(x, y, z)
        f = []
        def quad(a, b, c, d):
            f.append([a, b, c])
            f.append([a, c, d])
        # z0 / z1 faces
        quad(p(x0, y0, z0), p(x1, y0, z0), p(x1, y1, z0), p(x0, y1, z0))
        quad(p(x0, y0, z1), p(x1, y0, z1), p(x1, y1, z1), p(x0, y1, z1))
        # x faces
        quad(p(x0, y0, z0), p(x0, y1, z0), p(x0, y1, z1), p(x0, y0, z1))
        quad(p(x1, y0, z0), p(x1, y1, z0), p(x1, y1, z1), p(x1, y0, z1))
        # y faces
        quad(p(x0, y0, z0), p(x1, y0, z0), p(x1, y0, z1), p(x0, y0, z1))
        quad(p(x0, y1, z0), p(x1, y1, z0), p(x1, y1, z1), p(x0, y1, z1))
        return f

    def ground(self, x0, x1, y0, y1, z=0.0):
        a, b, c, d = (self._v(x0, y0, z), self._v(x1, y0, z),
                      self._v(x1, y1, z), self._v(x0, y1, z))
        return [[a, b, c], [a, c, d]]

    def pyramid(self, cx, cy, half, z0, z1):
        base = [(cx - half, cy - half, z0), (cx + half, cy - half, z0),
                (cx + half, cy + half, z0), (cx - half, cy + half, z0)]
        apex = self._v(cx, cy, z1)
        ids = [self._v(*b) for b in base]
        return [[ids[0], ids[1], apex], [ids[1], ids[2], apex],
                [ids[2], ids[3], apex], [ids[3], ids[0], apex]]


def build_scene():
    m = MB()
    f_ground = m.ground(-10, 70, -10, 40)
    f_a = m.box(0, 12, 0, 12, 0, 20)
    f_b = m.box(40, 52, 0, 12, 0, 20)
    f_sliver = m.box(12, 40, 0, 12, 20, 21.5)
    f_canopy = m.box(12, 20, 2, 10, 6, 14)
    f_fake = m.pyramid(30, 30, 7, 11, 17)
    f_car = m.box(20, 24, 18, 20, 0, 1.5)
    F = np.asarray(f_ground + f_a + f_b + f_sliver + f_canopy + f_fake + f_car,
                   np.int64)
    n = [len(f_ground), len(f_a), len(f_b), len(f_sliver),
         len(f_canopy), len(f_fake), len(f_car)]
    lab = np.concatenate([np.full(k, c) for k, c in
                          zip(n, [2, 1, 1, 1, 3, 1, 7])]).astype(np.int64)
    evi = np.concatenate([np.full(k, c) for k, c in
                          zip(n, [1, 1, 1, 2, 1, 1, 1])]).astype(np.int64)
    conf = np.concatenate([np.full(k, c) for k, c in
                           zip(n, [0.8, 0.9, 0.9, 0.35, 0.7, 0.85, 0.8])])
    V = np.asarray(m.verts, np.float64)
    ranges = {"ground": (0, len(f_ground)), "A": (len(f_ground), len(f_a)),
              "B": (len(f_ground) + len(f_a), len(f_b)),
              "sliver": (len(f_ground) + len(f_a) + len(f_b), len(f_sliver)),
              "canopy": (len(f_ground) + len(f_a) + len(f_b) + len(f_sliver), len(f_canopy)),
              "fake": (len(f_ground) + len(f_a) + len(f_b) + len(f_sliver) + len(f_canopy),
                       len(f_fake)),
              "car": (len(f_ground) + len(f_a) + len(f_b) + len(f_sliver)
                      + len(f_canopy) + len(f_fake), len(f_car))}
    return V, F, lab, evi, conf, ranges


def test_two_buildings_split_and_fake_roof_rejected():
    V, F, lab, evi, conf, r = build_scene()
    inst, vinst, rows, stats, _fc = bi.compute_instances(V, F, lab, evi, conf)

    acc = [x for x in rows if x["kind"] == "building" and x["status"] == "accepted"]
    assert len(acc) == 2, rows
    assert stats["buildings_accepted"] == 2

    def face_block(name):
        return np.arange(r[name][0], r[name][0] + r[name][1])

    fa, fb = face_block("A"), face_block("B")
    ids_a = set(inst[fa].tolist())
    ids_b = set(inst[fb].tolist())
    assert ids_a == {inst[fa[0]]} and 0 not in ids_a
    assert ids_b == {inst[fb[0]]} and 0 not in ids_b
    assert ids_a != ids_b, "the two boxes merged into one instance"

    # canopy (label 3) never claimed; pyramid rejected by the wall gate
    assert (inst[face_block("canopy")] == 0).all()
    fake = face_block("fake")
    assert inst[fake][0] == 0, "floating roof-like pyramid became a building"
    rej = [x for x in rows if x["kind"] == "building" and x["status"] != "accepted"]
    assert any("wall_fraction" in x["status"] for x in rej), rows

    # sliver never forms a third accepted building
    sliver = face_block("sliver")
    claimed_sliver = set(inst[sliver].tolist())
    assert claimed_sliver <= {0, inst[fa[0]], inst[fb[0]]}, \
        "sliver created a third building instance"


def test_vehicle_instance():
    V, F, lab, evi, conf, r = build_scene()
    inst, vinst, rows, stats, _fc = bi.compute_instances(V, F, lab, evi, conf)
    acc = [x for x in rows if x["kind"] == "vehicle" and x["status"] == "accepted"]
    assert len(acc) == 1
    car = np.arange(r["car"][0], r["car"][0] + r["car"][1])
    assert (vinst[car] == 1).all()
    # vehicle area sanity: 2*(4*2) + 2*(4*1.5) + 2*(2*1.5) = 34 m^2
    assert 30 <= acc[0]["area_m2"] <= 40


def _write_mesh(tmp_path, V, F):
    p = os.path.join(tmp_path, "mesh.ply")
    bi.write_ply(p, V.astype(np.float32), F)
    return p, mesh_io.mesh_digest(mesh_io.load_mesh(p))


def test_bindings_reject_mismatches(tmp_path):
    V, F, lab, evi, conf, _r = build_scene()
    p, digest = _write_mesh(tmp_path, V, F)

    bi.load_attributes(_attrs(tmp_path, F, count=len(F), good=True), F)  # ok
    with pytest.raises(ValueError):
        bi.load_attributes(_attrs(tmp_path, F, count=len(F) + 1, good=True), F)
    with pytest.raises(ValueError):
        bi.load_attributes(_attrs(tmp_path, F, count=len(F), good=False), F)

    man = {"meshes": {"A": {"path": p, "digest": digest, "coordinate_frame": "t",
                            "units": "m", "up_axis": "z",
                            "transform": {"type": "identity"}}}}
    mp = os.path.join(tmp_path, "ok.json")
    json.dump(man, open(mp, "w"))
    V2, F2, entry, M = bi.load_mesh_entry(mp, "A")
    assert np.allclose(V2, V) and (F2 == F).all()

    bad = json.loads(json.dumps(man))
    bad["meshes"]["A"]["digest"] = "0" * 64
    mp2 = os.path.join(tmp_path, "bad.json")
    json.dump(bad, open(mp2, "w"))
    with pytest.raises(ValueError):
        bi.load_mesh_entry(mp2, "A")


def _attrs(tmp_path, F, count, good=True):
    import hashlib
    sha1 = hashlib.sha1(F.astype("<i8").tobytes()).hexdigest() if good else "deadbeef"
    p = os.path.join(tmp_path, f"attrs_{count}_{int(good)}.npz")
    np.savez(p, face_count=np.array([count], np.int64),
             face_order_sha1=np.array([sha1]))
    return p
