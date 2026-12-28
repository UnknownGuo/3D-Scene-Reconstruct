"""CPU PyCOLMAP smoke test. Synthetic parallax, no survey images or held-out frames."""
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

import gap_results
import gap_survey
import global_diagnostic
import guided
from coreio import fingerprint, load, save, sha


def survey(root):
    """Thirteen nadir cameras looking at three textured planes, one missing model view."""
    (root/"photos").mkdir()
    metric = root/"metric"
    metric.mkdir()
    w, h, f = 512, 384, 480
    (metric/"cameras.txt").write_text(f"1 SIMPLE_RADIAL {w} {h} {f} {w/2} {h/2} 0\n")
    (metric/"points3D.txt").touch()
    poses, rows = [], []
    rng = np.random.default_rng(73)
    texture = rng.integers(0, 256, (3, 1024, 1536), dtype=np.uint8)
    for j in range(3):
        texture[j] = cv2.GaussianBlur(texture[j], (3,3), .7)
        for _ in range(1500):
            x, y = rng.integers([0,0], [1500,1000])
            cv2.circle(texture[j], (int(x),int(y)), int(rng.integers(2,7)), int(rng.choice([5,245])), -1)
    v, u = np.mgrid[:h, :w]
    centers = [(x,y,40.+rng.uniform(-.75,.75)) for y in [-4.,0.,4.] for x in [-8.,-3.,3.,8.]]
    for i, (x,y,z) in enumerate(centers+[(0.,2.,39.8)]):
        name = f"F{i:06d}.JPG"
        image = np.zeros((h,w), "u1")
        for layer, height in enumerate([0.,4.,7.]):
            xx = x + (u+.5-w/2)*(z-height)/f
            yy = y - (v+.5-h/2)*(z-height)/f
            tile = cv2.remap(texture[layer], (768+xx*14).astype("f"), (512-yy*14).astype("f"),
                             cv2.INTER_LINEAR)
            keep = [np.ones_like(xx, bool), (xx>=-7)&(xx<0)&(yy>=-10)&(yy<9),
                    (xx>=3)&(xx<12)&(yy>=-8)&(yy<4)][layer]
            image[keep] = tile[keep]
        photo = root/"photos"/name
        Image.fromarray(image).save(photo, quality=97)
        poses.append(f"{i+1} 0 1 0 0 {-x} {y} {z} 1 {name}\n\n")
        rows.append(dict(name=name, role="model", camera=0, w=w, h=h, x=x, y=y, z=z,
                         dt=f"2026:01:01 00:00:{i:02d}", gimbal_pitch=-90, gimbal_yaw=0,
                         rel_alt=z, sha256=sha(photo)))
    (metric/"images.txt").write_text("".join(poses[:-1]))
    save(root/"source.json", dict(digest=fingerprint(rows), files=rows))
    save(root/"models.json", dict(source=fingerprint(rows), registered=12, total=13,
                                  missing=[rows[-1]["name"]], index=0, model_counts={"0":12}))
    save(root/"alignment.json", dict(source=fingerprint(rows), registered=12,
        model_sha=sha(root/"models.json"), hashes={p.name:sha(p) for p in metric.iterdir()}))


class SolveAndReopen(unittest.TestCase):
    def test_all_three_methods_produce_bound_models_and_reject_mutations(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        survey(root)
        primary = sha(root / "models.json")
        work = root / "local_recovery"
        missing = load(root / "models.json")["missing"]

        def solve():
            gap_survey.run(root, "base", 900)
            guided.check(root, "base", "guided", [3., 27, .8, .7])
            global_diagnostic.run_diagnostic(root, "base", "guided", "global")
            return [sha(work / label / "summary.json") for label in ("base", "guided", "global")]

        summaries = solve()
        self.assertEqual(summaries, solve())
        self.assertEqual(primary, sha(root / "models.json"))
        for label in ("base", "guided", "global"):
            result, poses = gap_results.assess(work, label, primary, missing)
            self.assertEqual(result["binding"], "verified")
            self.assertEqual(list(poses), missing)
            self.assertEqual(load(work / label / "summary.json")["component_counts"], [1])
        for path in ("base/g000/sparse/0/images.bin", "guided/g000/verified.json",
                     "global/g000/models.json", "base/g000/features.db"):
            f = work / path
            original = f.read_bytes()
            f.write_bytes(original + b" ")
            with self.subTest(path=path), self.assertRaises(ValueError):
                gap_results.assess(work, "global", primary, missing)
            f.write_bytes(original)
        self.assertEqual(summaries, solve())

    def test_same_settings_cannot_substitute_a_different_parent(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        survey(root)
        work = root / "local_recovery"
        params = [3., 27, .8, .7]
        gap_survey.run(root, "local1", 900)
        guided.check(root, "local1", "guide1", params)
        global_diagnostic.run_diagnostic(root, "local1", "guide1", "all1")
        # These are independent real solves, not renamed or re-signed handoffs.
        gap_survey.run(root, "local2", 900)
        guided.check(root, "local1", "guide2", params)
        for tag, file in (("local", "plan.json"), ("guide", "input.json")):
            self.assertEqual(sha(work/(tag+"1")/file), sha(work/(tag+"2")/file))
        primary = gap_results.diagnostic.Registration(root)
        for labels in (("local2", "guide1", "all1"), ("local1", "guide2", "all1")):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                gap_results.read_group(work, labels, primary)
        data, _, _ = gap_results.read_group(work, ("all1", "local1", "guide1"), primary)
        self.assertEqual([v["binding"] for v in data["records"]], ["verified"]*3)
        self.assertEqual(load(root/"models.json")["registered"], 12)
