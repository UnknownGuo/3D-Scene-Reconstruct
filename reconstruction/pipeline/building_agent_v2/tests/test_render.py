"""CPU tests for src/render.py, including exact screen-space reprojection.

Run with python3 -B tests/test_render.py. BL may point to another 5.2.2 binary.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures_render"
if __name__ != "__main__" or "--" not in sys.argv:
    sys.path.insert(0, str(ROOT / "src"))
    import isolate
    from PIL import Image


def generate_fixture(path):
    """Axis-aligned synthetic calibration cube. No site or asset data."""
    import bpy
    scene = bpy.context.scene
    obj = scene.objects["Cube"]
    obj.name = "校验立方体"
    obj.location = (0, 1, 2)
    obj.data.materials.clear()
    mat = bpy.data.materials.new("Vermilion")
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.85, .01, .01, 1.)
    obj.data.materials.append(mat)
    # Deliberately unusable world, camera, light and border. Review must
    # ignore them while preserving the actual mesh material.
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (1., 0., 1., 1.)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 100
    scene.objects["Light"].data.energy = 1.e6
    scene.camera.location = (0, 100, 500)
    scene.render.use_border = True
    scene.render.border_max_x = .2
    bpy.ops.wm.save_as_mainfile(filepath=str(path))


def generate_in_sandbox(folder):
    # Only the synthetic cube lives in this fixture. All review renders,
    # including rejected frames, go through the real platform runner.
    cmd = ["/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
           "--new-session", "--cap-drop", "ALL", "--clearenv", "--ro-bind", "/usr", "/usr",
           "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
           "--setenv", "HOME", "/tmp", "--setenv", "LANG", "C.UTF-8",
           "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1",
           "--ro-bind", str(isolate.BL.parent), "/blender",
           "--ro-bind", str(Path(__file__).resolve()), "/tests/test_render.py",
           "--bind", str(folder), "/out", "--chdir", "/out",
           "/blender/blender", "-b", "-t", "3", "--offline-mode", "-noaudio",
           "--factory-startup", "-Y", "--python-exit-code", "11",
           "-P", "/tests/test_render.py", "--", "generate", "/out/base.blend"]
    subprocess.run(cmd, env={"PATH": "/usr/bin"}, timeout=90, check=True)


def pinhole_mask(asset, camera, size):
    """Independent signed-edge rasterization of projected coarse triangles."""
    import numpy as np
    xyz = np.asarray(asset["vertices"])
    cam = xyz @ np.asarray(camera["R"]).T + camera["t"]
    assert cam[:, 2].min() > 0
    uvz = cam @ np.asarray(camera["K"]).T
    x0, y0, x1, y1 = camera["crop"]
    w, h = size
    uv = (uvz[:, :2] / uvz[:, 2:] - [x0, y0]) * [w / (x1 - x0), h / (y1 - y0)]
    y, x = np.ogrid[.5:h:1, .5:w:1]
    expected = np.zeros((h, w), bool)
    for face in asset["faces"]:
        triangle = uv[face]
        sides = [(b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
                 for a, b in zip(triangle, np.roll(triangle, -1, axis=0))]
        expected |= (np.minimum.reduce(sides) >= 0) | (np.maximum.reduce(sides) <= 0)
    return expected


class TestReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FIXTURES.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=FIXTURES)
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)
        cls.inputs = cls.dir / "input"
        cls.inputs.mkdir()
        cls.model = cls.inputs / "base.blend"
        generate_in_sandbox(cls.inputs)
        # Looking along -X from (6,1,2). The nearest cube face is at depth 5.
        camera = dict(width=2048, height=1536,
                      K=[[1000, 0, 978.25], [0, 800, 818.75], [0, 0, 1]],
                      R=[[0, 1, 0], [0, 0, -1], [-1, 0, 0]], t=[-1, 2, 6])
        views = [dict(camera, name="crop.JPG", crop=[620, 331, 1695, 1138]),
                 dict(camera, name="portrait.JPG", crop=[694, 248, 1221, 1430]),
                 dict(camera, name="whole.JPG", crop=None),
                 dict(camera, name="bad.JPG", crop=[300, 150, 200, 210])]
        asset = dict(target="test/local:cube", views=views, bounds=[[-1, 0, 1], [1, 2, 3]])
        (cls.inputs / "asset.json").write_text(json.dumps(asset))

    def render(self, view, mode, success=True, inputs=None, model=None):
        out = Path(tempfile.mkdtemp(dir=self.dir))
        model = model or self.model
        model_data = model.read_bytes()
        args = ["/in", "/model.blend", "/out", view, mode]
        try:
            isolate.run("render", inputs or self.inputs, out, args, model=model)
        except RuntimeError as exc:
            if success:
                raise
            self.assertEqual(isolate.read(out / "render.receipt.json")["code"], 11)
            self.assertFalse((out / "render.png").exists())
            return str(exc)
        finally:
            self.assertEqual(model_data, model.read_bytes())
        self.assertTrue(success, "invalid input was accepted")
        data = json.loads((out / "render.json").read_bytes())
        self.assertEqual((view, mode), (data["view"], data["mode"]))
        with Image.open(out / "render.png") as png:
            self.assertEqual((data["width"], data["height"]), png.size)
            self.assertEqual("RGB", png.mode)
            return data, png.copy()

    def test_projection(self):
        for name, crop in (("crop.JPG", [620, 331, 1695, 1138]),
                           ("portrait.JPG", [694, 248, 1221, 1430]),
                           ("whole.JPG", [0, 0, 2048, 1536])):
            with self.subTest(name=name):
                data, png = self.render(name, "mask")
                self.assertEqual(data["crop"], crop)
                self.assertEqual(max(png.size), 900)
                self.assertEqual(set(png.getdata()), {(0, 0, 0), (255, 255, 255)})
                x, y, r, b = crop
                sx, sy = png.width / (r-x), png.height / (b-y)
                self.assertEqual(data["scale"], [sx, sy])
                # Independent pinhole bounds of the visible front face.
                expected = ((978.25 - 200 - x) * sx, (818.75 - 160 - y) * sy,
                            (978.25 + 200 - x) * sx, (818.75 + 160 - y) * sy)
                self.assertIsNotNone(png.getbbox())
                for actual, wanted in zip(png.getbbox(), expected):
                    self.assertLessEqual(abs(actual - wanted), 1)

    def test_material_and_background(self):
        for mode in ("textured", "clay"):
            with self.subTest(mode=mode):
                data, png = self.render("crop.JPG", mode)
                _, green, _ = png.getpixel((0, 0))
                self.assertGreater(green, 100)
                k = data["K"]
                r, g, b = png.getpixel((round(k[0][2]), round(k[1][2])))
                if mode == "textured":
                    self.assertGreater(r, 2*g)
                else:
                    self.assertLess(max(r, g, b) - min(r, g, b), 40)
                    self.assertGreater(g, 70)
                    self.assertGreater(max(abs(m-c) for m,c in zip((r,g,b), png.getpixel((0, 0)))), 30)

    def test_inspection_views(self):
        for view in ("orbit:50:30", "detail:校验立方体"):
            with self.subTest(view=view):
                data, png = self.render(view, "mask")
                self.assertIsNone(data["crop"])
                left, top, right, bottom = png.getbbox()
                self.assertGreater(min(left, top, png.width-right, png.height-bottom), 10)
                self.assertGreater(min(right-left, bottom-top), 200)

    def test_fixture_reprojection(self):
        import numpy as np
        for label, frame in [("tower", "F000040.JPG"), ("hall", "F000470.JPG")]:
            with self.subTest(label=label):
                source = FIXTURES.parent / "fixtures_evidence" / label / "input"
                if not (source / "asset.json").is_file():
                    self.skipTest("requires local evidence fixtures")
                asset = isolate.read(source / "asset.json")
                camera = next(v for v in asset["views"] if v["name"] == frame)
                base = self.dir / label
                isolate.run("scene", source, base, ["init", "/in", "/out"])
                self.assertTrue(isolate.read(base / "init.json")["ok"])
                meta, image = self.render(frame, "mask", inputs=source, model=base / "base.blend")
                self.assertEqual(meta["crop"], camera["crop"])
                expected = pinhole_mask(asset, camera, image.size)
                rendered = np.asarray(image)[:, :, 0] > 0
                self.assertTrue(0 < expected.sum() < expected.size)
                error = np.count_nonzero(rendered ^ expected)
                iou = (rendered & expected).sum() / (rendered | expected).sum()
                print(f"{label} {frame} {image.size} mismatched_pixels={error} IoU={iou:.8f}")
                self.assertGreaterEqual(iou, .9999)

    def test_invalid_inputs(self):
        self.assertIn("invalid crop", self.render("bad.JPG", "mask", False))
        self.assertIn("unknown or duplicate", self.render("missing.JPG", "clay", False))
        self.assertIn("unknown detail object", self.render("detail:absent", "mask", False))


if __name__ == "__main__":
    if "--" in sys.argv and sys.argv[sys.argv.index("--") + 1] == "generate":
        generate_fixture(Path(sys.argv[-1]))
    else:
        unittest.main()
