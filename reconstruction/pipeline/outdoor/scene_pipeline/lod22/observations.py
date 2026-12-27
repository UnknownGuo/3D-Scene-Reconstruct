"""Registered modeling observations in the exact local metre frame of Outdoor assembly."""

from functools import lru_cache

import numpy as np
from plyfile import PlyData

from coreio import fingerprint, load, require, sha
from ..calibration import dense_sources, verify_calibration


class PointIndex:
    """Index the memory-mapped fused cloud once. Materialize only one building window."""

    def __init__(self, cloud, origin):
        self.vertices = PlyData.read(cloud, mmap=True)["vertex"]
        self.origin = np.asarray(origin, float)
        require(self.origin.shape == (3,) and np.isfinite(self.origin).all(), "scene origin")
        x = self.vertices["x"]
        for axis in "xyz":
            require(np.isfinite(self.vertices[axis]).all(), "nonfinite fused point")
        self.order = np.argsort(x, kind="stable")
        self.x = x[self.order]

    def window(self, obj):
        # Same metre guard bands as the product builder's observe.py.
        v = obj["v"]
        low = v.min(0) + self.origin - [1.25, 1.25, 4.0]
        high = v.max(0) + self.origin + [1.25, 1.25, 8.0]
        a, b = np.searchsorted(self.x, [low[0], high[0]])
        ids = self.order[a:b]
        for j, axis in enumerate("yz", 1):
            t = self.vertices[axis][ids]
            ids = ids[(t >= low[j]) & (t <= high[j])]
        return np.column_stack([self.vertices[k][ids] for k in "xyz"]) - self.origin


def cameras(scene, origin):
    for i, name in enumerate(scene.names):
        require(
            name in scene.allowed and scene.allowed[name]["role"] == "model", "unapproved camera"
        )
        R, t, C, K, w, h = scene.fs[name]
        require(
            np.isfinite(K).all() and K[0, 0] > 0 and K[1, 1] > 0 and w > 0 and h > 0,
            "camera intrinsics",
        )
        require(
            np.max(abs(R @ C + t)) < 1e-4
            and np.max(abs(R @ R.T - np.eye(3))) < 1e-4
            and np.linalg.det(R) > 0,
            "camera rigidity",
        )
        yield dict(sequence=i, name=name, role="modeling", R=R, C=C - origin, K=K, shape=(h, w))


class Survey:
    """Reuse the verified model cameras. No scan of the original photography or holdout directory."""

    def __init__(self, root):
        from observation import Scene

        verify_calibration(root)
        scene = Scene(root, check=True, semantic=True)
        origin = np.r_[scene.o, 0.0]
        self.cameras = list(cameras(scene, origin))
        self.points = PointIndex(scene.cloud, origin)
        fusion = load(root / "fusion.json")
        require(fusion.get("inputs") == dense_sources(root), "changed dense sources")
        require(fusion["points"] == self.points.vertices.count, "fusion point count")
        require(sha(scene.cloud) == fusion["cloud"], "changed point cloud")
        self.proof = dict(
            source=scene.source["digest"],
            origin_m=origin,
            point_count=fusion["points"],
            cloud_sha=fusion["cloud"],
            calibration_sha=fingerprint(self.cameras),
            n_cameras=len(self.cameras),
            depth_sha=sha(root / "depth.json"),
            semantic_sha=sha(root / "semantic.json"),
            plan_sha=fusion["params"],
            extent_sha=sha(root / "geometry/extent.json"),
        )
        depths = {r["name"]: r["z_sha"] for r in load(root / "depth.json")["frames"]}

        @lru_cache(maxsize=2)
        def depth(name):
            image = scene.read_depth(name)
            require(
                image.shape == scene.fs[name][-2:][::-1] and np.isfinite(image).all(),
                "invalid depth map",
            )
            require(
                sha(scene.depth / (name + ".geometric.bin")) == depths[name], "changed model depth"
            )
            image.flags.writeable = False
            return image

        self.depth = lambda camera: depth(camera["name"])

    def for_building(self, obj, objects):
        neighbors = [other for key, other in objects.items() if key != obj["oid"]]
        return self.points.window(obj), dict(
            cameras=self.cameras, depth=self.depth, neighbors=neighbors
        )
