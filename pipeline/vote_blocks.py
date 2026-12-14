"""Spatial ownership and resumable voting. A single BVH compares every block."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from common import _sha256_file


def plan_blocks(vertices, faces, width_m):
    """Assign each triangle once, never clip it at tile boundaries."""
    if not np.isfinite(width_m) or width_m <= 0:
        raise ValueError("tile width must be finite and positive")
    xy = vertices[faces, :2].mean(axis=1, dtype=np.float64)
    if not len(xy) or not np.isfinite(xy).all():
        raise ValueError("invalid face centroids")
    keys = np.floor(xy / width_m).astype(np.int64)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    starts = 1 + np.flatnonzero(np.any(np.diff(keys[order], axis=0), axis=1))
    return [(tuple(map(int, keys[ids[0]])), ids) for ids in np.split(order, starts)]


class BlockScene:
    """Open3D returns the global nearest hit, with a block-local primitive ID."""

    def __init__(self, vertices, faces, width_m):
        import open3d as o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.entries = []
        self.face_maps = {}
        for tile, ids in plan_blocks(vertices, faces, width_m):
            used, local = np.unique(faces[ids].ravel(), return_inverse=True)
            geom = self.scene.add_triangles(
                o3d.core.Tensor(vertices[used].astype(np.float32)),
                o3d.core.Tensor(local.reshape(-1, 3).astype(np.uint32)))
            self.face_maps[geom] = ids
            self.entries.append(dict(tile=tile, faces=len(ids), vertices=len(used),
                                     global_ids_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()))
        keys = sorted(self.face_maps)
        if keys != list(range(len(keys))):
            raise RuntimeError("unexpected Open3D geometry IDs")
        self.offsets = np.cumsum([0]+[len(self.face_maps[g]) for g in keys])
        self.global_ids = np.concatenate([self.face_maps[g] for g in keys])
        if not np.array_equal(np.sort(self.global_ids), np.arange(len(faces))):
            raise ValueError("tile omission or duplicate face")
        self.hits = np.zeros(len(keys), np.int64)

    def cast_rays(self, rays):
        out = self.scene.cast_rays(rays)
        hit = np.isfinite(out["t_hit"].numpy())
        geom = out["geometry_ids"].numpy()[hit].astype(np.int64)
        prim = out["primitive_ids"].numpy()
        # Changing the returned tensor in place preserves the production voter API.
        idx = self.offsets[geom] + prim[hit]
        if np.any(idx >= self.offsets[geom+1]):
            raise RuntimeError("bad block primitive ID")
        prim[hit] = self.global_ids[idx]
        self.hits += np.bincount(geom, minlength=len(self.entries))
        return out


def identity(files, settings):
    data = {"files": [_sha256_file(p) for p in files], "settings": settings}
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


class Checkpoint:
    """Commit immutable numeric state then atomically publish its digest and prefix."""

    def __init__(self, path, binding, nframes):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.binding = binding
        self.prefix = hashlib.sha256()
        self.marker = self.path / "current.json"
        self.start = 0
        self.snapshot = None
        if self.marker.is_file():
            self.snapshot = json.loads(self.marker.read_text())
            if self.snapshot["binding"] != binding:
                raise ValueError("checkpoint input/config/code mismatch")
            self.start = self.snapshot["frames"]
            if not 0 < self.start <= nframes:
                raise ValueError("bad checkpoint frame index")

    def note(self, done_file):
        self.prefix.update(bytes.fromhex(_sha256_file(done_file)))

    def _file(self, k):
        return self.path / f"prefix-{k:07d}.npz"

    def save(self, k, arrays, counters, rejected, holes, voxels):
        if k != counters["read_frames"]:
            raise ValueError("checkpoint frame count mismatch")
        extra = dict(counters=dict(counters), rejected=dict(rejected),
                     holes=[[a,b,n] for (a,b),n in holes.items()],
                     voxels=[[label,list(xyz),dict(item,frames=sorted(item["frames"]))]
                             for (label,xyz),item in voxels.items()])
        file = self._file(k)
        with tempfile.NamedTemporaryFile(dir=self.path, delete=False) as tmp:
            np.savez(tmp, metadata=json.dumps(extra, allow_nan=False), **arrays)
        os.replace(tmp.name, file)
        snapshot = dict(frames=k, prefix=self.prefix.hexdigest(), binding=self.binding,
                        sha256=_sha256_file(file))
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path, delete=False) as tmp:
            json.dump(snapshot, tmp)
        os.replace(tmp.name, self.marker)
        if self.snapshot is not None and self.snapshot["frames"] != k:
            self._file(self.snapshot["frames"]).unlink(missing_ok=True)
        self.snapshot = snapshot

    def restore(self, arrays, counters, rejected, holes, voxels):
        file = self._file(self.start)
        if (self.prefix.hexdigest() != self.snapshot["prefix"]
                or _sha256_file(file) != self.snapshot["sha256"]):
            raise ValueError("checkpoint prefix or content mismatch")
        with np.load(file, allow_pickle=False) as z:
            extra = json.loads(z["metadata"].item())
            if extra["counters"]["read_frames"] != self.start:
                raise ValueError("checkpoint counters do not match prefix")
            for name, dest in arrays.items():
                val = z[name]
                if dest.shape != val.shape or dest.dtype != val.dtype or not np.isfinite(val).all():
                    raise ValueError("invalid checkpoint array: " + name)
                dest[:] = val
        counters.update(extra["counters"])
        rejected.update(extra["rejected"])
        holes.update({(a,b):n for a,b,n in extra["holes"]})
        for label, xyz, item in extra["voxels"]:
            voxels[label,tuple(xyz)] = dict(item,frames=set(item["frames"]))
