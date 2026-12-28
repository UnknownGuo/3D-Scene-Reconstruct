"""Check values in their original representation before a narrowing conversion."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest

import numpy as np

from dense import checkmap
from geometry import depth
from observation import pile, survey
from recover_mvs import one
from scene_pipeline import contact
from scene_pipeline.welded import exchange, rtmodel, smoke
from scene_pipeline.welded.rtmodel import storemesh, readmesh


class Encoding(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.v = np.array([[0., 0, 0], [1., 0, 0], [1., 1, 0], [0., 1, 0]])
        self.faces = np.array([[0, 1, 2], [0, 2, 3]])

    def test_short_rectangular_and_normal_depth(self):
        path = self.path / "tiny.bin"
        for side in (1, 2, 5, 6, 8, 480):
            width = side if side != 5 else side + 1
            payload = np.arange(1, side * width + 1, dtype="<f4").reshape(side, width)
            with self.subTest(side=side):
                path.write_bytes(f"{width}&{side}&1&".encode() + payload.tobytes())
                self.assertEqual(checkmap(path, width, side, 1), payload.size)
                np.testing.assert_array_equal(one(path, (width, side), 1).reshape(payload.shape), payload)
                np.testing.assert_array_equal(depth(path), payload)

    def test_reject_wrong_channel_and_trailing_bytes(self):
        path = self.path / "bad.bin"
        payload = np.ones((6, 6), dtype="<f4").tobytes()
        for data in (b"6&6&1&" + payload[:-1], b"6&6&1&" + payload + b"\0",
                     b"6&6&3&" + payload, b"0&6&1&", b"6&6&", b"-6&-6&1&" + payload):
            path.write_bytes(data)
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                depth(path)

    def test_observation_capacity_and_no_partial_output(self):
        q = SimpleNamespace(size=1, shape=(1, 1), work=self.path)
        one_frame = (np.array([0]), np.array([1.], dtype="f"))
        limit = np.iinfo(np.uint16).max
        for n in (7, limit):
            count, agrees, quant = pile(q, [one_frame] * n, [.5], "surface")
            self.assertEqual(int(count.item()), n)
            self.assertEqual(int(agrees.item()), n)
            self.assertEqual(quant.item(), 1.)
        for n in (limit + 1, limit + 2):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "capacity"):
                pile(q, [one_frame] * n, [.5], "surface")
        q.names = range(limit + 1)
        with patch("observation.cloud_grid") as create, self.assertRaisesRegex(ValueError, "capacity"):
            survey(q)
        create.assert_not_called()
        self.assertEqual(list(self.path.iterdir()), [])

    def put(self, groups):
        return exchange.put(self.path, "example", "Terrain", "terrain", self.v, self.faces,
                            "asphalt", "observed", groups=groups)

    def test_face_groups_before_int32_conversion(self):
        for value in [2.75, np.array([2, 3.5]), True, "2", 2**32 + 2, -2**31 - 1,
                      np.array([0, 2**31], dtype=np.uint64), [2], [[1], [2]]]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.put(value)
        self.assertFalse(list(self.path.rglob("*.npz")))

    def test_scalar_and_signed_group_limits(self):
        for group in [2, np.int64(2), np.array([-2**31, 2**31 - 1], dtype="i8")]:
            p = self.put(group)
            actual = exchange.read(p, coded=True)["groups"]
            self.assertEqual(actual.dtype, np.dtype("<i4"))
            np.testing.assert_array_equal(actual, np.broadcast_to(group, (len(self.faces),)))
            p.unlink()

    def test_corrupt_encoded_group_is_rejected_on_read(self):
        p = self.put(3)
        with np.load(p, allow_pickle=False) as original:
            data = dict(original)
        for group in (np.array([2, 4.5]), np.array([1, 2**32], dtype="i8"), np.array([1])):
            np.savez(p, **dict(data, groups=group))
            with self.assertRaises(ValueError):
                exchange.read(p)

    def test_invalid_mesh_is_rejected_before_write(self):
        dest = self.path / "m.ply"
        for faces in (np.array([[0, 1, -1]]), np.array([[0, 1, 2**32 + 2]]),
                      np.array([[0, 1, 4]]), np.array([[0, 1., 2.5]]), self.faces[:, :2]):
            with self.subTest(faces=faces), self.assertRaises(ValueError):
                storemesh(dest, self.v, faces)
        with np.errstate(over="ignore"):
            for scale in [np.nan, np.inf, 1.e50]:
                with self.subTest(scale=scale), self.assertRaises(ValueError):
                    storemesh(dest, self.v * scale, self.faces)
        self.assertFalse(dest.exists())
        storemesh(dest, self.v, self.faces)
        np.testing.assert_array_equal(readmesh(dest)[1], self.faces)

    def test_xml_reference_is_only_used_for_omitted_frequency(self):
        cfg = {"reference_frequency_hz": 3.5e9, "materials": {}}
        rtmodel.emit_xml(self.path, [], cfg)
        for value in (0, -1, np.nan, np.inf, -np.inf, False, True, "0"):
            with self.subTest(freq=value), self.assertRaises(ValueError):
                rtmodel.emit_xml(self.path, [], cfg, freq=value)
        with self.assertRaises(ValueError):
            rtmodel.emit_xml(self.path, [], dict(cfg, reference_frequency_hz=0))
        rtmodel.emit_xml(self.path, [], cfg, freq=np.float64(4.9e9))

    def test_terrain_requires_no_fictitious_removal(self):
        entities = {"Terrain": {"kind": "terrain", "meta": {}}}
        self.assertEqual(smoke._families(None, self.path, entities), ([], set()))

    def test_contact_config_rejects_ambiguous_limits(self):
        for threshold in [False, -1, float("nan"), float("inf"), "1"]:
            cfg = json.dumps({"road": {"contact_m": threshold}})
            with patch.object(Path, "read_text", return_value=cfg), self.assertRaises(ValueError):
                contact.contact_limit()

    def test_loaded_material_override_and_invalid_scalar(self):
        from scene_pipeline.welded import scene_tools

        params = dict(relative_permittivity=4., conductivity=.01, thickness=.2,
                      scattering_coefficient=0., xpd_coefficient=0.)
        cfg = dict(reference_frequency_hz=3.5e9, materials=dict(example=dict(
            parameters=params, frequency_overrides={"4900000000": dict(conductivity=.02)})))
        (self.path / "manifest.json").write_text("{}")
        (self.path / "materials.json").write_text(json.dumps(cfg))
        self.assertEqual(rtmodel.frequency_params(cfg, "example", None), params)
        self.assertEqual(rtmodel.frequency_params(cfg, "example", 4.9e9)["conductivity"], .02)
        for value in [0, False, np.inf, -1, np.nan]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                scene_tools.load(self.path, frequency_hz=value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                rtmodel.frequency_params(cfg, "example", value)
