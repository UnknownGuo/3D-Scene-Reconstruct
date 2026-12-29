"""Real sparse publication, recovery, and handoff to metric geometry."""
import shutil
import unittest
from unittest.mock import patch

import pycolmap as pc

import dense
import sfm
from coreio import load, save, sha
from test_sfm_recovery import SparseFixture


class SparseArtifacts(SparseFixture, unittest.TestCase):
    @staticmethod
    def selected(root):
        return root / "sparse" / str(load(root / "models.json")["index"])

    def change_geometry(self, root, field):
        folder = self.selected(root)
        m = pc.Reconstruction(folder)
        if field == "focal":
            camera = next(iter(m.cameras.values()))
            params = camera.params.copy()
            params[0] *= 1.13
            camera.params = params
        elif field == "pose":
            frame = next(iter(m.frames.values()))
            pose = frame.rig_from_world
            frame.rig_from_world = pc.Rigid3d(pose.rotation, pose.translation + [0.1, 0, 0])
        else:
            point = next(iter(m.points3D.values()))
            point.xyz = point.xyz + [0.1, 0, 0]
        m.write_binary(folder)
        self.assertEqual(pc.Reconstruction(folder).num_reg_images(), self.count)

    def reject(self, root):
        before = self.snapshot(root)
        for name, run in (("stage", self.stage), ("direct", lambda p: sfm.extract(p, self.src)),
                          ("alignment", dense.align)):
            with self.subTest(reader=name):
                with self.assertRaises(ValueError):
                    run(root)
                self.assertEqual(before, self.snapshot(root))
                self.assertFalse((root / "alignment.json").exists())

    def test_outer_receipt_includes_actual_component_and_survives_metric_handoff(self):
        root = self.root
        self.assertFalse(self.stage(root))
        selected = self.selected(root)
        names = {"cameras.bin", "images.bin", "points3D.bin", "frames.bin", "rigs.bin"}
        self.assertEqual({p.name for p in selected.iterdir()}, names)
        originals = {str(p.relative_to(root)): sha(p) for p in selected.iterdir()}
        outer = load(self.outer)["outputs"]
        self.assertEqual(set(outer), {"features.json", "matches.json", "models.json", "matches.db",
                                      "sparse/manifest.json", *originals})
        self.assertEqual({k: outer[k] for k in originals}, originals)
        self.assertTrue(self.stage(root))
        self.assertEqual(len(dense.align(root)), self.count)
        self.assertEqual(pc.Reconstruction(root / "metric").num_reg_images(), self.count)
        dense.verify_alignment(root, self.src["digest"])
        self.change_geometry(root, "focal")
        with self.assertRaises(ValueError):
            dense.verify_alignment(root, self.src["digest"])

    def test_readable_replacement_is_rejected_before_and_after_outer_publication(self):
        for field in ("focal", "pose", "point"):
            for published in (False, True):
                with self.subTest(field=field, published=published):
                    root = self.clone(field + str(published))
                    if published:
                        self.assertFalse(self.stage(root))
                    self.change_geometry(root, field)
                    self.reject(root)

    def test_complete_inventory_including_optional_colmap_files_is_mandatory(self):
        for i, file in enumerate(sorted(self.selected(self.seed).iterdir())):
            root = self.clone(str(i))
            self.assertFalse(self.stage(root))
            candidate = self.selected(root) / file.name
            with self.subTest(file=file.name), patch.object(pc, "Reconstruction") as reader:
                candidate.unlink()
                self.reject(root)
                candidate.write_bytes(file.read_bytes() + b"!")
                self.reject(root)
                reader.assert_not_called()

    def test_shadow_directory_links_and_unbound_receipts_are_refused(self):
        for state in ("text", "extra", "nested", "hardlink", "symlink", "directory", "root_link",
                      "missing_manifest", "link_manifest", "link_feature", "link_match", "link_model"):
            with self.subTest(state=state):
                root = self.clone(state)
                self.assertFalse(self.stage(root))
                folder = self.selected(root)
                if state == "text":
                    pc.Reconstruction(folder).write_text(folder)
                elif state == "extra":
                    (folder / "extra.bin").touch()
                elif state == "nested":
                    (folder / "unused").mkdir()
                elif state in ("directory", "root_link"):
                    p = folder if state == "directory" else root / "sparse"
                    shutil.rmtree(p)
                    p.symlink_to(self.seed / p.relative_to(root))
                elif state == "missing_manifest":
                    (root / "sparse/manifest.json").unlink()
                else:
                    paths = {"link_feature": "features.json", "link_match": "matches.json",
                             "link_model": "models.json", "link_manifest": "sparse/manifest.json"}
                    p = root / paths[state] if state in paths else folder / "cameras.bin"
                    p.unlink()
                    donor = self.seed / p.relative_to(root)
                    if state == "hardlink":
                        p.hardlink_to(donor)
                    else:
                        p.symlink_to(donor)
                self.reject(root)

    def test_invalid_or_substituted_index_never_selects_another_directory(self):
        for i, index in enumerate((False, -1, 0.0, "0", "../metric", 1)):
            root = self.clone(f"index{i}")
            if index == 1:
                shutil.copytree(self.selected(root), root / "sparse/1")
            record = dict(load(root / "models.json"), index=index)
            save(root / "models.json", record)
            with self.subTest(index=index), patch.object(pc, "Reconstruction") as reader:
                self.reject(root)
                reader.assert_not_called()

    def test_changing_match_and_model_receipts_together_cannot_resign_the_solver(self):
        import sqlite3
        from contextlib import closing
        for published in (False, True):
            root = self.clone(str(published))
            if published:
                self.assertFalse(self.stage(root))
            db = root / "matches.db"
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("PRAGMA user_version = 31")
            match = root / "matches.json"
            self.assertNotEqual(load(match)["database"], sha(db))
            save(match, dict(load(match), database=sha(db)))
            model = root / "models.json"
            save(model, dict(load(model), matches_sha=sha(match)))
            with self.subTest(published=published):
                self.reject(root)

    def test_output_changed_during_the_native_read_is_not_returned_or_aligned(self):
        for kind in ("direct", "align"):
            root = self.clone(kind)
            native = pc.Reconstruction

            def replace(path):
                result = native(path)
                (path / "frames.bin").unlink()
                return result

            with self.subTest(kind=kind), patch.object(pc, "Reconstruction", side_effect=replace):
                with self.assertRaises(ValueError):
                    if kind == "direct":
                        sfm.extract(root, self.src)
                    else:
                        dense.align(root)
                self.assertFalse((root / "alignment.json").exists())
                self.assertFalse((root / "metric").exists())


    def test_mapper_interrupted_after_writing_and_restarted_in_an_empty_directory(self):
        root = self.root
        shutil.rmtree(root / "sparse")
        (root / "models.json").unlink()
        old = self.snapshot(root)
        native = pc.incremental_mapping
        calls = []

        def interrupted(db, images, sparse, **kwargs):
            self.assertEqual(list(sparse.iterdir()), [])
            calls.append(sparse)
            result = native(db, images, sparse, **kwargs)
            self.assertTrue((sparse / str(next(iter(result))) / "images.bin").is_file())
            if len(calls) == 1:
                raise InterruptedError("late native interruption")
            return result

        with patch.object(pc, "incremental_mapping", side_effect=interrupted), \
                patch.object(pc, "match_exhaustive") as rematch:
            with self.assertRaisesRegex(InterruptedError, "late native"):
                self.stage(root)
            self.assertEqual(old, self.snapshot(root))
            self.assertFalse(self.stage(root))
            self.assertTrue(self.stage(root))
            self.assertEqual(len(calls), 2)
            self.assertNotEqual(calls[0], calls[1])
            rematch.assert_not_called()

    def test_interrupted_publication_restores_only_unchanged_solver_outputs(self):
        root = self.root
        shutil.rmtree(root / "sparse")
        (root / "models.json").unlink()

        def crash(path, obj):
            if path == root / "models.json":
                raise InterruptedError("before public receipt")
            save(path, obj)

        with patch.object(sfm, "save", side_effect=crash), \
                self.assertRaisesRegex(InterruptedError, "public receipt"):
            self.stage(root)
        self.assertFalse(self.outer.exists())
        self.assertFalse((root / "models.json").exists())
        manifest = root / "sparse/manifest.json"
        self.assertTrue(manifest.is_file())
        saved = sha(manifest)
        for case in ("registered", "points", "missing_field", "trailing", "lost_proof", "linked_proof"):
            with self.subTest(case=case):
                copy = shutil.copytree(root, self.work / case, symlinks=True)
                path = copy / "sparse/manifest.json"
                rec = load(path)
                if case in ("lost_proof", "linked_proof"):
                    (copy / sfm.PENDING).unlink()
                    if case == "linked_proof":
                        (copy / sfm.PENDING).symlink_to(root / sfm.PENDING)
                elif case == "trailing":
                    path.write_bytes(path.read_bytes() + b" ")
                else:
                    if case == "registered":
                        rec["registered"] -= 1
                        rec["model_counts"][str(rec["index"])] -= 1
                    elif case == "points":
                        rec["points"] = 0
                    else:
                        del rec["total"]
                    save(path, rec)
                before = self.snapshot(copy)
                for attempt in range(2):
                    with self.assertRaises(ValueError):
                        self.stage(copy)
                    self.assertEqual(self.snapshot(copy), before)
        altered = shutil.copytree(root, self.work / "broken", symlinks=True)
        next((altered / "sparse").glob("*/cameras.bin")).unlink()
        with patch.object(pc, "incremental_mapping") as mapper:
            with self.assertRaises(ValueError):
                self.stage(altered)
            self.assertFalse((altered / "models.json").exists())
            self.assertFalse((altered / "receipts/sparse.json").exists())
            self.assertFalse(self.stage(root))
            self.assertTrue(self.stage(root))
            self.assertEqual(sha(root / "models.json"), saved)
            self.assertFalse((root / sfm.PENDING).exists())
            mapper.assert_not_called()

    def test_native_writer_cannot_smuggle_a_different_focal_length_into_the_first_receipt(self):
        root = self.root
        shutil.rmtree(root / "sparse")
        (root / "models.json").unlink()
        native = pc.incremental_mapping

        def changed(*args, **kwargs):
            models = native(*args, **kwargs)
            folder = args[2] / str(next(iter(models)))
            other = pc.Reconstruction(folder)
            cam = next(iter(other.cameras.values()))
            params = cam.params.copy()
            params[0] *= 1.13
            cam.params = params
            other.write_binary(folder)
            return models

        with patch.object(pc, "incremental_mapping", side_effect=changed):
            with self.assertRaises(ValueError):
                self.stage(root)
        for path in ("models.json", "sparse", "receipts/sparse.json"):
            self.assertFalse((root / path).exists())

    def test_legacy_uncertified_files_are_preserved_without_resigning(self):
        root = self.root
        (root / "sparse/manifest.json").unlink(missing_ok=True)
        (root / "models.json").unlink()
        old = self.snapshot(root)
        with patch.object(pc, "incremental_mapping") as mapper:
            with self.assertRaises(ValueError):
                self.stage(root)
            mapper.assert_not_called()
        self.assertEqual(old, self.snapshot(root))

    @staticmethod
    def replace_publication(root, record):
        save(root / "sparse/manifest.json", record)
        save(root / "models.json", record)

    def test_corresponding_receipts_still_require_typed_index_counts_and_actual_files(self):
        original = load(self.root / "models.json")
        for delta in ({"index": False}, {"index": -1}, {"index": 2}, {"registered": True},
                      {"model_counts": []}, {"model_counts": {"0": False}},
                      {"model_counts": {"0": self.count - 1}}, {"model_counts": {"01": 1}},
                      {"source": "other"}, {"files": {}}):
            with self.subTest(change=delta):
                self.replace_publication(self.root, dict(original, **delta))
                self.reject(self.root)
        self.replace_publication(self.root, original)
        (self.root / "sparse/7").mkdir()
        self.reject(self.root)

    def test_multiple_components_have_a_complete_inventory_and_nonzero_selection(self):
        root = self.root
        shutil.rmtree(root / "sparse")
        (root / "models.json").unlink()

        def multiple(db, images, folder, **kwargs):
            result = {}
            for key in (7, 12):
                target = folder / str(key)
                target.mkdir()
                model = pc.Reconstruction(self.selected(self.seed))
                model.write_binary(target)
                result[key] = model
            return result

        with patch.object(pc, "incremental_mapping", side_effect=multiple):
            self.assertFalse(self.stage(root))
        self.assertEqual(self.selected(root).name, "7")
        self.assertEqual(len(load(self.outer)["outputs"]), 4 + 1 + 2 * 5)
        self.assertTrue(self.stage(root))
        (root / "sparse/12/rigs.bin").unlink()
        self.reject(root)

    def test_published_job_rejects_changed_outer_and_inner_reissue(self):
        for state in ("receipt", "step", "outputs", "link", "both"):
            root = self.clone(state)
            self.assertFalse(self.stage(root))
            outer = root / "receipts/sparse.json"
            if state == "link":
                outer.rename(root / "other")
                outer.symlink_to(root / "other")
            elif state == "both":
                self.replace_publication(root, dict(load(root / "models.json"), sec=0))
            elif state == "receipt":
                save(outer, [])
            else:
                save(outer, dict(load(outer), **{state: {}}))
            with self.subTest(state=state):
                self.reject(root)

    def test_unchanged_handoff_paths_must_not_hide_a_new_generation(self):
        root = self.root
        native = pc.Reconstruction

        def replace(path):
            result = native(path)
            self.replace_publication(root, dict(load(root / "models.json"), sec=0))
            return result

        with patch.object(pc, "Reconstruction", side_effect=replace), \
                self.assertRaisesRegex(ValueError, "during read"):
            sfm.extract(root, self.src)

    def test_changed_input_at_end_of_alignment_does_not_publish_metric_files(self):
        root = self.root
        original = load(root / "models.json")
        reader = dense.read_cam

        def change(path):
            self.replace_publication(root, dict(original, sec=0))
            return reader(path)

        with patch.object(dense, "read_cam", side_effect=change), \
                self.assertRaisesRegex(ValueError, "during alignment"):
            dense.align(root)
        self.assertFalse((root / "alignment.json").exists())
        self.assertFalse((root / "metric").exists())
        self.replace_publication(root, original)
        self.assertEqual(len(dense.align(root)), self.count)

    def test_paired_dense_inputs_must_belong_to_one_certified_owner(self):
        owner = self.root
        dense.align(owner)
        pair = self.work / "paired"
        pair.mkdir()
        for name in ("models.json", "alignment.json", "sparse", "metric",
                     "matches.json", "matches.db", "features.json"):
            (pair / name).symlink_to(owner / name)
        link = dict(child=self.src["digest"], cameras=sha(owner / "alignment.json"))
        save(pair / "link.json", link)
        dense.verify_alignment(pair, self.src["digest"])
        for field in ("child", "cameras"):
            save(pair / "link.json", dict(link, **{field: "different"}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "split sparse"):
                dense.verify_alignment(pair, self.src["digest"])
        save(pair / "link.json", [])
        with self.assertRaisesRegex(ValueError, "split sparse"):
            dense.verify_alignment(pair, self.src["digest"])
        save(pair / "link.json", link)
        (pair / "sparse").unlink()
        (pair / "sparse").symlink_to(self.seed / "sparse")
        with self.assertRaisesRegex(ValueError, "split sparse"):
            dense.verify_alignment(pair, self.src["digest"])

    def test_unfinished_destination_link_or_file_does_not_launch_a_solver(self):
        root = self.root
        (root / "models.json").unlink()
        sparse = root / "sparse"
        shutil.rmtree(sparse)
        for case in ("file", "link"):
            if case == "file":
                sparse.write_text("existing data")
            else:
                sparse.symlink_to(self.seed / "sparse")
            with self.subTest(case=case), patch.object(pc, "incremental_mapping") as mapper:
                with self.assertRaisesRegex(ValueError, "sparse destination"):
                    sfm.extract(root, self.src)
                mapper.assert_not_called()
            sparse.unlink()

    def test_mapper_schedule_boundary_and_no_component_refusal(self):
        root = self.root
        shutil.rmtree(root / "sparse")
        (root / "models.json").unlink()
        receipt = load(root / "matches.json")
        for n in (450, 451):
            with self.subTest(count=n), patch.object(pc, "incremental_mapping", return_value={}) as mapper:
                with self.assertRaisesRegex(ValueError, "no reconstructed model"):
                    sfm.solve(root, root / "photos", [self.src["files"][0]] * n, receipt, sha(root / "matches.json"))
                options = mapper.call_args.kwargs["options"]
                defaults = pc.IncrementalPipelineOptions()
                self.assertEqual(options.num_threads, 8)
                self.assertEqual([options.random_seed, options.mapper.random_seed,
                                  options.triangulation.random_seed], [73] * 3)
                for name in ("ba_global_frames_ratio", "ba_global_points_ratio"):
                    self.assertEqual(getattr(options, name), 1.25 if n > 450 else getattr(defaults, name))
                self.assertEqual(load(root / "failure.json")["model_counts"], {})
                self.assertFalse((root / "models.json").exists())
                self.assertFalse((root / "sparse").exists())

    def test_foreign_solver_view_cannot_be_signed(self):
        root = self.root
        shutil.rmtree(root / "sparse")
        (root / "models.json").unlink()
        receipt = load(root / "matches.json")

        def valid_model(db, images, folder, **kwargs):
            model = pc.Reconstruction(self.selected(self.seed))
            (folder / "0").mkdir()
            model.write_binary(folder / "0")
            return {0: model}

        with patch.object(pc, "incremental_mapping", side_effect=valid_model):
            with self.assertRaisesRegex(ValueError, "foreign image"):
                sfm.solve(root, root / "photos", self.src["files"][:-1], receipt, sha(root / "matches.json"))
        self.assertFalse((root / "models.json").exists())
        self.assertFalse((root / "sparse").exists())

    def test_partial_paired_inheritance_is_not_a_local_alignment(self):
        dense.align(self.root)
        owner = self.clone("other")
        shutil.copytree(self.root / "metric", owner / "metric")
        shutil.rmtree(self.root / "metric")
        (self.root / "metric").symlink_to(owner / "metric")
        for link in (None, {"child": "wrong", "cameras": "wrong"}):
            if link is not None:
                save(self.root / "link.json", link)
            with self.subTest(link=link), self.assertRaisesRegex(ValueError, "split sparse"):
                dense.verify_alignment(self.root, self.src["digest"])

    def test_nonselected_component_cannot_include_an_unapproved_image(self):
        root = self.root
        shutil.rmtree(root / "sparse")
        (root / "models.json").unlink()

        def multiple(db, images, folder, **kwargs):
            result = {}
            for key in (7, 12):
                target = folder / str(key)
                target.mkdir()
                model = pc.Reconstruction(self.selected(self.seed))
                if key == 12:
                    model.images[next(iter(model.reg_image_ids()))].name = "alien.jpg"
                model.write_binary(target)
                result[key] = model
            return result

        with patch.object(pc, "incremental_mapping", side_effect=multiple):
            with self.assertRaisesRegex(ValueError, "foreign image"):
                self.stage(root)
        self.assertFalse((root / "models.json").exists())
        self.assertFalse((root / "sparse").exists())
        self.assertFalse(self.outer.exists())

    def test_explicit_link_record_cannot_be_ignored_in_a_local_workspace(self):
        dense.align(self.root)
        save(self.root / "link.json", {"child": self.src["digest"],
                                       "cameras": sha(self.root / "alignment.json")})
        with self.assertRaisesRegex(ValueError, "split sparse"):
            dense.verify_alignment(self.root, self.src["digest"])

    def test_duplicate_approved_names_are_rejected_in_each_component(self):
        def multiple(db, images, folder, **kwargs):
            models = {}
            for key in (7, 12):
                target = folder / str(key)
                target.mkdir()
                model = pc.Reconstruction(self.selected(self.seed))
                if key == changed:
                    first, second, *_ = model.reg_image_ids()
                    model.images[second].name = model.images[first].name
                model.write_binary(target)
                models[key] = model
            return models

        for changed in (7, 12):
            with self.subTest(component=changed):
                root = self.clone(str(changed))
                shutil.rmtree(root / "sparse")
                (root / "models.json").unlink()
                with patch.object(pc, "incremental_mapping", side_effect=multiple):
                    with self.assertRaisesRegex(ValueError, "foreign image"):
                        self.stage(root)
                for rel in ("models.json", "sparse", "receipts/sparse.json"):
                    self.assertFalse((root / rel).exists())

    def test_linked_solver_directory_never_gets_a_manifest(self):
        from scene_pipeline.sparse import inventory

        root = self.root
        shutil.rmtree(root / "sparse")
        (root / "models.json").unlink()
        other = self.work / "other-solve"
        (other / "0").mkdir(parents=True)
        self.model.write_binary(other / "0")
        counts = {"0": self.count}
        files = inventory(other, counts, published=False)
        self.assertEqual(len(files), 5)
        before = self.snapshot(other)
        alias = self.work / "linked"
        alias.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "linked sparse directory"):
            inventory(alias, counts, published=False)

        def link(db, photos, staging, **kwargs):
            staging.rmdir()
            staging.symlink_to(other)
            return {0: self.model}

        with patch.object(pc, "incremental_mapping", side_effect=link) as solver:
            with self.assertRaisesRegex(ValueError, "linked sparse directory"):
                self.stage(root)
            solver.assert_called_once()
        self.assertEqual(self.snapshot(other), before)
        for name in ("sparse", ".sparse-pending.json", "models.json", "receipts/sparse.json"):
            self.assertFalse((root / name).exists())
            self.assertFalse((root / name).is_symlink())
