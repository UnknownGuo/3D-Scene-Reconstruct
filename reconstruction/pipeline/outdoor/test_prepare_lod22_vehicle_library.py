"""A closed, source-bound template may be repacked; open or mismatched assets may not."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from coreio import load, save, sha
from prepare_lod22_vehicle_library import prepare
from scene_pipeline.bridge.components import closed


class PrepareClosedVehicle(unittest.TestCase):
    def fixtures(self, root, open_body=False):
        raw, ref = root / "raw", root / "ref"
        raw.mkdir(); ref.mkdir()
        pieces = [trimesh.creation.box(extents=(1.4, 0.7, 0.45))]
        for x, y in ((-0.6,-0.5),(-0.6,0.5),(0.6,-0.5),(0.6,0.5)):
            pieces.append(trimesh.creation.box(extents=(0.12, *([0.14]*2)),
                                              transform=trimesh.transformations.translation_matrix((x,y,-0.23))))
        verts = np.concatenate([m.vertices for m in pieces])
        mats = np.full(verts.shape, 150, dtype=np.uint8)
        contacts = np.asarray([[p.centroid[0],p.centroid[1],p.vertices[:,2].min()] for p in pieces[1:]])
        names = np.array([f"wheel-{i}" if i else "body" for i,p in enumerate(pieces) for _ in p.vertices])
        off = np.cumsum([0] + [len(p.vertices) for p in pieces[:-1]])
        faces = np.concatenate([p.faces + j for p,j in zip(pieces,off)])
        np.savez(raw/"car.npz", v=verts, f=faces, rgb=mats, contacts=contacts, names=names)
        extent = np.ptp(verts, axis=0).tolist()
        save(raw/"library.json", {"choices":{"car":{"sha256":sha(raw/"car.npz"),"dims":extent,"span":extent}}})
        payload, rows = dict(n=5, contacts=contacts), []
        for i, mesh in enumerate(pieces):
            f = mesh.faces[1:] if open_body and not i else mesh.faces
            payload.update({f"v{i}":mesh.vertices, f"f{i}":f})
            rows.append(dict(vertices=len(mesh.vertices), faces=len(f), open_edges=0, non_manifold_edges=0, cgal=0))
        np.savez(ref/"car.npz", **payload)
        save(ref/"manifest.json", {"car":dict(origin_sha=sha(raw/"car.npz"), sha=sha(ref/"car.npz"), parts=rows,
                                                combined=dict(faces=sum(r["faces"] for r in rows),vertices=len(verts)))})
        return raw,ref,sha(ref/"manifest.json"),root/"out",contacts,verts,faces

    def approve(self, raw, ref):
        # Trusted nominal dimensions need not equal the occupied mesh bounds.
        spec, proof = load(raw / "library.json"), load(ref / "manifest.json")
        car = spec["choices"]["car"]
        car["dims"] = [1, 2, 3]
        save(raw / "library.json", spec)
        proof["unused"] = {}
        save(ref / "manifest.json", proof)
        digest = sha(ref / "manifest.json")
        catalog = raw.parent / "catalog.json"
        save(catalog, dict(closed_manifest_sha256=digest, choices={"car": dict(
            dims=car["dims"], span=car["span"], source_asset_sha256=car["sha256"],
            closed_asset_sha256=proof["car"]["sha"])}))
        self.enterContext(patch("prepare_lod22_vehicle_library.CATALOG", catalog))
        return digest

    def test_geometry_contact_and_source_lineage_are_preserved(self):
        with TemporaryDirectory() as t:
            raw,ref,_,out,c,v,f=self.fixtures(Path(t))
            proof = self.approve(raw, ref)
            prepare(raw, ref, proof, out, require_catalog=True)
            with np.load(out/"car.npz",allow_pickle=False) as payload:
                np.testing.assert_array_equal(payload["contacts"],c)
                np.testing.assert_array_equal(payload["v"],v)
                np.testing.assert_array_equal(payload["f"],f)
                self.assertTrue(closed(payload["v"],payload["f"]))
            row=load(out/"library.json")["choices"]["car"]
            self.assertEqual(row["source_asset_sha256"],sha(raw/"car.npz"))
            self.assertEqual(row["closed_asset_sha256"],sha(ref/"car.npz"))
            self.assertEqual(row["sha256"],sha(out/"car.npz"))
            self.assertEqual(row["dims"],[1,2,3])
            self.assertEqual(row["span"], np.ptp(v, axis=0).tolist())
            with self.assertRaisesRegex(ValueError,"destination must be new"):
                prepare(raw,ref,proof,out)

    def test_unverified_dimensions_cannot_override_mesh(self):
        with TemporaryDirectory() as t:
            raw, ref, proof, out, *_ = self.fixtures(Path(t))
            path = raw / "library.json"
            source = load(path)
            for key in ("dims", "span"):
                for value in (None, [0] * 3, [999] * 3, [1, 2], [True, 2, 3]):
                    with self.subTest(key=key, value=value):
                        row = dict(source["choices"]["car"])
                        if value is None:
                            del row[key]
                        else:
                            row[key] = value
                        save(path, {"choices": {"car": row}})
                        with self.assertRaisesRegex(ValueError, key):
                            prepare(raw, ref, proof, out)
                        self.assertFalse(out.exists())

    def test_catalog_requires_full_roster_and_original_metadata(self):
        with TemporaryDirectory() as t:
            raw, ref, _, out, *_ = self.fixtures(Path(t))
            proof = self.approve(raw, ref)
            path = raw / "library.json"
            spec = load(path)
            for field in ("dims", "span"):
                with self.subTest(field=field):
                    row = dict(spec["choices"]["car"])
                    row[field] = [1.2, 1.3, 1.4]
                    save(path, {"choices": {"car": row}})
                    with self.assertRaisesRegex(ValueError, field):
                        prepare(raw, ref, proof, out)
                    self.assertFalse(out.exists())
            save(path, spec)
            catalog = raw.parent / "catalog.json"
            for field in ("source_asset_sha256", "closed_asset_sha256"):
                with self.subTest(field=field):
                    data = load(catalog)
                    original = data["choices"]["car"][field]
                    data["choices"]["car"][field] = "0" * 64
                    save(catalog, data)
                    with self.assertRaisesRegex(ValueError, "catalog digest"):
                        prepare(raw, ref, proof, out)
                    self.assertFalse(out.exists())
                    data["choices"]["car"][field] = original
                    save(catalog, data)
            data = load(catalog)
            data["choices"]["unused"] = {}
            save(catalog, data)
            with self.assertRaisesRegex(ValueError, "roster"):
                prepare(raw, ref, proof, out)
            self.assertFalse(out.exists())

    def test_production_requires_catalog_even_with_valid_geometry(self):
        with TemporaryDirectory() as t:
            raw, ref, proof, out, *_ = self.fixtures(Path(t))
            with self.assertRaisesRegex(ValueError, "catalog"):
                prepare(raw, ref, proof, out, require_catalog=True)
            self.assertFalse(out.exists())

    def test_open_part_rejected_even_with_digest_and_claimed_proof(self):
        with TemporaryDirectory() as t:
            raw,ref,proof,out,*_=self.fixtures(Path(t),open_body=True)
            with self.assertRaisesRegex(ValueError,"invalid closed vehicle shell"):
                prepare(raw,ref,proof,out)
            self.assertFalse(out.exists())

    def test_float32_contact_between_closed_parts_is_rejected(self):
        with TemporaryDirectory() as t:
            raw, ref, _, out, *_ = self.fixtures(Path(t))
            with np.load(raw / "car.npz") as a, np.load(ref / "car.npz") as b:
                src, fixed = dict(a), dict(b)
            # A 1 nm gap disappears at Blender precision. No individual part self-intersects.
            shift = 0.08 - 1e-9
            src["v"][src["names"] == "wheel-1", 1] += shift
            fixed["v1"][:, 1] += shift
            for data in (src, fixed):
                data["contacts"][0, 1] += shift
            np.savez(raw / "car.npz", **src)
            np.savez(ref / "car.npz", **fixed)
            spec, proof = load(raw / "library.json"), load(ref / "manifest.json")
            extent = np.ptp(src["v"], axis=0).tolist()
            spec["choices"]["car"].update(sha256=sha(raw / "car.npz"), dims=extent, span=extent)
            proof["car"].update(origin_sha=sha(raw / "car.npz"), sha=sha(ref / "car.npz"))
            save(raw / "library.json", spec)
            save(ref / "manifest.json", proof)
            with self.assertRaisesRegex(ValueError, "self-intersecting vehicle shell"):
                prepare(raw, ref, sha(ref / "manifest.json"), out)
            self.assertFalse(out.exists())

    def test_refuses_changed_archive(self):
        with TemporaryDirectory() as t:
            raw,ref,proof,out,*_=self.fixtures(Path(t))
            with (ref/"car.npz").open("ab") as f: f.write(b"test corrupt archive")
            with self.assertRaisesRegex(ValueError,"closed vehicle digest mismatch"):
                prepare(raw,ref,proof,out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
