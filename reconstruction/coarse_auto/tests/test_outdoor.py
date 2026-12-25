"""Synthetic checks for the optional frozen outdoor adapter. No raw data needed."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import outdoor as o


def frame():
    return dict(
        name="image.jpg",
        R=np.eye(3).tolist(),
        t=[0, 0, 0],
        center=[0, 0, 0],
        K=[[15.0, 0, 15], [0, 15.0, 15], [0, 0, 1.0]],
        shape=[30, 30],
    )


def det(cid=7):
    m = np.ones((12, 12), np.uint8)
    return dict(
        cid=cid,
        cap5=False,
        mask=dict(x=9, y=9, w=12, h=12, data=np.packbits(m).tobytes().hex(), q=0.89),
    )


class Adapter(unittest.TestCase):
    def test_only_registered_model(self):
        def registered(rows, views):
            d = o.fingerprint(rows)
            src = dict(files=rows, digest=d)
            names = dict(frames=[dict(name=n, sha256="hash") for n in views])
            return o.registered(
                src,
                views,
                dict(source=d, images=views),
                dict(images=dict.fromkeys(views)),
                names,
                names,
            )

        allowed = dict(name="a.jpg", role="model")
        excluded = dict(name="b.jpg", role="check")
        self.assertEqual(list(registered([allowed, excluded], ["a.jpg"])[0]), ["a.jpg"])
        for names in [["b.jpg"], ["absent.jpg"], ["a.jpg", "a.jpg"], []]:
            with self.assertRaises(ValueError):
                registered([allowed, excluded], names)
        with self.assertRaises(ValueError):
            registered([allowed, allowed], ["a.jpg"])
        for n in ["../evil.jpg", "away/file.jpg", "/image.jpg"]:
            with self.assertRaises(ValueError):
                registered([dict(name=n, role="model")], [n])

    def test_depth_layout(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "view.bin"
            z = np.arange(12, dtype="<f4").reshape(3, 4)
            p.write_bytes(b"4&3&1&" + z.tobytes())
            np.testing.assert_array_equal(o.read_depth(p, z.shape), z)
            with self.assertRaises(ValueError):
                o.read_depth(p, [4, 3])
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                o.read_depth(p, z.shape)

    def test_vote_specificity(self):
        q = np.array(
            [
                [0.0, 0.0, 5.0],
                [-1.0, -1.0, 5.0],
                [-50, 0, 5],
                [1, 1, -2],
                [1, 1, 4.1],
                [1, 1, 4.7],
                [1, 1, 5.6],
            ],
            dtype="f",
        )
        d = np.full((30, 30), 5, dtype="f")
        mask = o.semantic_bits(d.shape, [det(2), det(2)])
        index = o.blocks(q, np.array([-60, -60, 0]), (240, 240))
        votes = np.zeros((len(q), 7), dtype="u2")
        o.point_votes(index, votes, frame(), d, mask)
        self.assertTrue(np.all(o.labels(votes, index[1]) == 0))
        o.point_votes(index, votes, frame(), d, mask)
        np.testing.assert_array_equal(o.labels(votes, index[1]), [2, 2, 0, 0, 0, 2, 2])
        for _ in range(2):
            o.point_votes(index, votes, frame(), d, o.semantic_bits(d.shape, [det(7)]))
        self.assertTrue(np.all(o.labels(votes, index[1]) == 0))

    def test_blocks_match_unbinned(self):
        rng = np.random.default_rng(121)
        cloud = rng.uniform((-60, -60, -5), (60, 60, 50), size=(35431, 3)).astype("f")
        depth = np.full((30, 30), 24, dtype="f")
        index = o.blocks(cloud, np.array([-60, -60, 0]), (240, 240))
        votes = np.zeros((len(cloud), 7), np.uint16)
        mask = o.semantic_bits(depth.shape, [det(6)])
        f = frame()
        o.point_votes(index, votes, f, depth, mask)
        a = cloud @ np.asarray(f["K"], "f").T
        z = a[:, 2]
        i = np.flatnonzero(
            (z > 0)
            & (a[:, 0] >= 0)
            & (a[:, 1] >= 0)
            & (a[:, 0] < 30 * z)
            & (a[:, 1] < 30 * z)
        )
        x, y = np.floor(a[i, :2] / z[i, None]).astype(int).T
        expected = np.zeros_like(votes)
        expected[i, 5] = (mask[y, x] != 0) & (abs(depth[y, x] - z[i]) <= 0.6)
        original = np.zeros_like(votes)
        original[index[1]] = votes
        self.assertGreater(expected.sum(), 0)
        np.testing.assert_array_equal(original, expected)

    def test_instance_bounds(self):
        d = det()
        d["mask"]["x"] = -1
        with self.assertRaises(ValueError):
            o.semantic_bits([30, 30], [d])
        with self.assertRaises(ValueError):
            o.semantic_bits([30, 30], [det(8)])

    def test_contour_inversion_and_ambiguity(self):
        ref = dict(key="car", center=[0.0, 0.0], z=5.0)

        def match(dd, items):
            return o.vehicle_contours(frame(), dd, items, np.zeros(3))

        (result,) = match([det()], [ref])
        self.assertEqual(result["quality"], 0.89)
        pts = 15 + ((np.array(result["outline"]) + 0.5) / 336 - 0.5) * result["size"]
        np.testing.assert_allclose(np.unique(np.round(pts, 5)), [9.5, 20.5])
        self.assertEqual(match([det(), det()], [ref]), [])
        self.assertEqual(match([det()], [ref, dict(ref, key="other")]), [])
        self.assertEqual(match([det(2)], [ref]), [])
        self.assertEqual(match([det()], []), [])

    def test_model_only_job_to_lock(self):
        # A tiny archive stands in for the old native file. Only the adapter
        # and the lock writer run in this test, with camera I/O isolated.
        import json
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "job"
            for rel in [
                "assembly",
                "masks",
                "geometry/legacy_masks",
                "mvs/sparse",
                "mvs/stereo/depth_maps",
            ]:
                (src / rel).mkdir(parents=True)
            entries = [
                dict(name=n, role=r)
                for n, r in [("a.jpg", "model"), ("b.jpg", "model"), ("c.jpg", "check")]
            ]
            views = ["a.jpg", "b.jpg"]
            cameras = [dict(frame(), name=n) for n in views]
            fp = o.fingerprint(entries)
            o.save(src / "source.json", dict(files=entries, digest=fp))
            o.save(src / "alignment.json", dict(unit="m"))
            o.save(
                src / "dense_plan.json",
                dict(source=fp, images=views, alignment=o.sha(src / "alignment.json")),
            )
            o.save(src / "undistorted.json", dict(images=dict.fromkeys(views, "input")))
            o.save(src / "masks/binding.json", {})
            sem = []
            depth = []
            for n in views:
                m = src / "masks" / (Path(n).stem + ".npz")
                d = src / "mvs/stereo/depth_maps" / (n + ".geometric.bin")
                np.savez(
                    m,
                    name=n,
                    input_sha="input",
                    binding=o.fingerprint({}),
                    rgb_shape=[30, 30, 3],
                    dets=json.dumps([det(2)]),
                )
                d.write_bytes(b"30&30&1&" + np.full((30, 30), 5, "<f4").tobytes())
                sem.append(dict(name=n, sha256=o.sha(m)))
                depth.append(dict(name=n, z_sha=o.sha(d)))
            o.save(src / "semantic.json", dict(frames=sem, source=o.fingerprint({})))
            o.save(src / "depth.json", dict(frames=depth))
            a = src / "assembly"
            o.save(a / "inventory.json", [])
            o.save(a / "domain.json", dict(views=views, extent=[0, 1, 0, 1]))
            o.save(
                src / "geometry/extent.json",
                dict(
                    bounds=[0, 1, 0, 1], shape=[2, 2], spacing=0.5, points=2, excluded=0
                ),
            )
            np.savez(
                src / "geometry/legacy_masks/votes.npz",
                xyz=np.array([[0.25, 0.25, 5], [0.75, 0.75, 6]], "f"),
                indices=[0, 1],
            )
            np.savez(a / "grid.npz", num=np.eye(2, dtype="i4"))
            np.savez(
                a / "land.npz", src=np.ones((2, 2), "u1"), cls=np.full((2, 2), 2, "u1")
            )
            np.savez(
                a / "materials.npz",
                reason=np.zeros((2, 2), "u1"),
                direct=np.zeros((2, 2), bool),
                counts=np.zeros((2, 2, 14), "u2"),
                rgb=np.zeros((2, 2, 3), "u1"),
            )
            np.savez(a / "water.npz", w=np.zeros((2, 2)))
            np.savez(a / "plane.npz", z=np.zeros((2, 2)))
            np.save(a / "built.npy", np.zeros((2, 2), bool))
            (a / "Scene.blend").write_bytes(b"numeric-adapter-test")

            def run(out):
                with (
                    patch.object(o, "cameras", return_value=cameras),
                    patch.object(
                        sys, "argv", ["tool", str(root), "job", out, "--id", "sample"]
                    ),
                ):
                    o.main()

            run("staging")
            lock = o.load(root / "staging/outdoor.lock.json")
            self.assertEqual([r["name"] for r in lock["scenes"][0]["frames"]], views)
            self.assertNotIn("c.jpg", json.dumps(lock))
            self.assertEqual(
                o.load(root / "staging/provenance.json")["counts"][
                    "excluded_from_model"
                ],
                1,
            )
            with np.load(root / "staging/assembly/evidence.npz") as votes:
                np.testing.assert_array_equal(votes["labels"], [2, 0])
            self.assertEqual(
                o.sha(a / "Scene.blend"), o.sha(root / "staging/assembly/V5.blend")
            )
            d.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed registered geometry"):
                run("modified")
            self.assertFalse((root / "modified/outdoor.lock.json").exists())

    def test_no_accidental_staging_into_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "old").mkdir()
            (root / "occupied").mkdir()
            for name in ["old", "old/nested", "../outside", "occupied"]:
                with self.assertRaises(ValueError):
                    o.adapt(root, "old", name, "example")
            self.assertEqual(list((root / "old").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
