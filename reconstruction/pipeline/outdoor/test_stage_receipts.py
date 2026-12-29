"""Exercise stage reuse on temporary outputs. No images, models or external jobs."""
import runpy
from test_job_fixtures import matched_db
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import product
import workflow
from coreio import X, fingerprint, load, save, sha


class StageReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'batch'
        self.root.mkdir()

    def test_product_valid_reuse(self):
        cmd = ['synthetic']
        save(self.root / 'first.json', {})
        with patch.object(product, 'safe_run', return_value={'exit': 0}) as execute:
            for _ in range(2):
                product.step(self.root, 'stage', cmd, ['first.json'])
            execute.assert_called_once()
            save(self.root / 'first.json', {'changed': True})
            with self.assertRaises(ValueError):
                product.step(self.root, 'stage', cmd, ['first.json'])

    def test_explicit_no_local_outputs(self):
        with patch.object(product, 'safe_run', return_value={'exit': 0}) as execute:
            for _ in range(2):
                product.step(self.root, 'pilot_diagnostic', ['synthetic'], [])
            execute.assert_called_once()

    def run_workflow(self):
        images = self.root.parent / 'images'
        images.mkdir(exist_ok=True)
        (self.root / 'photos').mkdir(exist_ok=True)

        def stage(cmd, *args):
            if Path(cmd[1]).name == 'preflight.py':
                save(self.root / 'source.json', dict(files=[], digest=fingerprint([])))
            else:
                self.assertEqual(Path(cmd[1]).name, 'sfm.py')
                matched_db(self.root)
            return {'exit': 0}

        with patch.object(workflow, 'dependency', return_value={}), \
                patch.object(workflow, 'safe_run', side_effect=stage) as execute:
            workflow.pipeline(self.root, 'sample', 'batch', images, 'sparse', None)
            return execute.call_count

    def test_outer_sparse_reuse_detects_pending_wal_even_when_main_file_is_unchanged(self):
        import sqlite3
        from contextlib import closing
        self.assertEqual(self.run_workflow(), 3)
        p = self.root / "matches.db"
        old = sha(p)
        with closing(sqlite3.connect(p)) as writer:
            writer.executescript("DELETE FROM matches; DELETE FROM two_view_geometries;")
            self.assertGreater((self.root / "matches.db-wal").stat().st_size, 0)
            self.assertEqual(sha(p), old)
            with self.assertRaises(ValueError):
                self.run_workflow()
        with self.assertRaises(ValueError):
            self.run_workflow()

    def test_outer_sparse_rollback_journal(self):
        self.run_workflow()
        path = self.root / "matches.db-journal"
        path.write_bytes(b"open transaction")
        with self.assertRaises(ValueError):
            self.run_workflow()
        path.unlink()
        self.assertEqual(self.run_workflow(), 0)

    def test_workflow_valid_reuse(self):
        self.assertEqual(self.run_workflow(), 3)
        self.assertEqual(self.run_workflow(), 0)
        save(self.root / 'matches.json', {'changed': True})
        with self.assertRaises(ValueError):
            self.run_workflow()

    def check_structure(self, drop_key=False, status=0, browse=None, changed_page=False):
        # The no-edit path deliberately shares assembly files with the floor batch.
        root = self.root
        raw = root.parent / 'images'
        raw.mkdir()
        src = dict(key='sample', root=str(raw), files=[], digest=fingerprint([]))
        save(root / 'instance.json', dict(site='sample', pilot='pilot', floor='floor',
                                         revision={}, images=str(raw)))
        for folder in [root, root.parent / 'pilot', root.parent / 'floor']:
            save(folder / 'source.json', src)
        assembly = root.parent / 'floor/assembly'
        assembly.mkdir()
        (root / 'assembly').symlink_to(assembly, target_is_directory=True)
        for name in ['Scene.blend', 'Scene.ui.json', 'qa.json', 'land.npz',
                     'render.npz', 'solids.npz', 'inventory.json']:
            (assembly / name).write_bytes(b'synthetic')
        save(root / 'structure.json', dict(source=src['digest'], parent='floor',
                                           old_scene=sha(assembly / 'Scene.blend'), applied=False))
        save(root / 'diagnostics/health.json', {})
        outputs = ['source.json', 'structure.json', 'diagnostics/health.json']
        outputs += ['assembly/' + p.name for p in assembly.iterdir()]
        record = {name: sha(root / name) for name in outputs}
        if drop_key:
            record.pop('assembly/land.npz')
            (assembly / 'land.npz').unlink()
        save(root / "timeline/structure.json", {'sha': record, 'execution': {'exit': status}})
        if browse is not None:
            (root / "Browse.html").write_text("test")
            save(root / "timeline/browse.json", dict(
                sha={"Browse.html": sha(root / "Browse.html")}, execution={"exit": browse}))
            if changed_page:
                (root / "Browse.html").write_text("changed")
        # No geometry or Blender imports needed to check a receipt.
        verify = runpy.run_path(str(X / 'runner.py'))['verify_round']
        with patch.dict(verify.__globals__, revision=lambda: {},
                        path_for=lambda site, batch: root.parent / batch):
            verify(root)

    def test_successful_viewer_cannot_sign_a_changed_page(self):
        with self.assertRaisesRegex(ValueError, "viewer changed"):
            self.check_structure(browse=0, changed_page=True)

    def test_successful_viewer_reopens_an_intact_page(self):
        self.check_structure(browse=0)

    def test_no_edit_handover(self):
        self.check_structure()

    def test_product_rejects_empty_receipt(self):
        save(self.root / 'timeline/stage.json', dict(call=fingerprint(['synthetic']), sha={}))
        with self.assertRaises(ValueError):
            product.step(self.root, 'stage', ['synthetic'], ['required.json'])

    def test_product_rejects_unexpected_output(self):
        save(self.root / 'other.json', {})
        hashes = {'other.json': sha(self.root / 'other.json')}
        save(self.root / 'timeline/stage.json', dict(call=fingerprint(['synthetic']), sha=hashes))
        with self.assertRaises(ValueError):
            product.step(self.root, 'stage', ['synthetic'], [])

    def test_workflow_rejects_subset_even_if_remaining_hashes_match(self):
        self.run_workflow()
        path = self.root / 'receipts/sparse.json'
        receipt = load(path)
        del receipt['outputs']['models.json']
        (self.root / 'models.json').unlink()
        save(path, receipt)
        with self.assertRaises(ValueError):
            self.run_workflow()

    def test_no_edit_missing_grid_not_reusable(self):
        with self.assertRaises(ValueError):
            self.check_structure(drop_key=True)

    def test_conditional_targets_keep_result_when_abstaining(self):
        targets = ['agent/result.json']
        for status in ('unchanged', 'accepted', 'abstain'):
            save(self.root / targets[0], {'status': status})
            expected = ['agent/result.json']
            if status != 'abstain':
                expected += ['agent/Building.blend', 'agent/decision.json', 'agent/asset-check.json']
            self.assertEqual(workflow.stage_outputs(self.root, 'edit', targets), expected)
        self.assertEqual(targets, ['agent/result.json'])

    def dense_receipts(self):
        from scene_pipeline.calibration import dense_sources
        from test_job_fixtures import depth_job, write_metric
        root = self.root
        source = load(root / "source.json")
        name = source["files"][0]["name"]
        write_metric(root, [name])
        plan = root / "dense_plan.json"
        save(plan, dict(source=source["digest"], images=[name], alignment=sha(root / "alignment.json")))
        files = {}
        for folder, key in (("depth_maps", "z_sha"), ("normal_maps", "n_sha")):
            path = root / "mvs/stereo" / folder / (name + ".geometric.bin")
            path.parent.mkdir(parents=True)
            path.write_bytes(folder.encode())
            files[key] = sha(path)
        (root / "mvs/stereo/fusion.cfg").write_text(name + "\n")
        img = root / "mvs/images" / name
        img.parent.mkdir()
        img.write_bytes(name.encode())
        save(root / "undistorted.json", dict(images={name: sha(img)}))
        save(root / "depth.json", dict(frames=[dict(name=name, **files)], execution=depth_job(root)))
        save(root / "fusion.json", dict(points=1, execution={"exit": 0}, params=sha(plan),
                                       inputs=dense_sources(root), cloud=sha(root / "mvs/fused.ply")))

    def test_vote_receipt_covers_water_and_evidence_used_by_builders(self):
        # Stop precisely at the boundary before builders copies the seven map files.
        class EndOfFixture(Exception):
            pass

        map_files = ['grid.npz', 'plane.npz', 'water.npz', 'water.json', 'domain.json',
                     'evidence.json', 'semantic_votes.npz']
        upstream = {
            'preflight.py': ['source.json'],
            'sfm.py': ['features.json', 'matches.json', 'matches.db', 'models.json'],
            'dense.py': ['alignment.json', 'dense_plan.json', 'depth.json', 'fusion.json',
                         'mvs/fused.ply'],
            'semantic.py': ['semantic.json', 'masks/binding.json'],
            'observation.py': ['geometry/extent.json', 'geometry/cloud.npz', 'geometry/survey.json'],
            'votes.py': ['map/' + name for name in map_files],
        }

        def stage(cmd, *args):
            step = Path(cmd[1]).name
            if step == 'builders.py':
                raise EndOfFixture
            for name in upstream[step]:
                save(self.root / name, {'synthetic': name})
            if step == "preflight.py":
                files = [dict(name="fixture.jpg", role="model")]
                save(self.root / "source.json", dict(files=files, digest=fingerprint(files)))
            elif step == "sfm.py":
                (self.root / "matches.db").unlink()
                matched_db(self.root)
            elif step == "dense.py":
                self.dense_receipts()
            return {'exit': 0}

        with patch.object(workflow, 'dependency', return_value={}), \
                patch.object(workflow, 'safe_run', side_effect=stage), \
                self.assertRaises(EndOfFixture):
            workflow.pipeline(self.root, 'sample', 'batch', self.root.parent, 'coarse', None)
        receipt = load(self.root / 'receipts/vote.json')
        for name in map_files:
            path = 'map/' + name
            self.assertEqual(receipt['outputs'].get(path), sha(self.root / path))

    def test_changed_database_rejects_outer_sparse_reuse(self):
        self.run_workflow()
        (self.root / "matches.db").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed sparse results"):
            self.run_workflow()

    def test_rejected_command_is_not_a_successful_stage(self):
        from scene_pipeline.receipts import CHAIN, TIMELINE, record_step

        for layout in (CHAIN, TIMELINE):
            for status in (13, -1, True, False, 0.0, "0", None):
                with self.subTest(layout=layout.folder, status=status):
                    path = self.root / layout.folder / "bad.json"
                    path.unlink(missing_ok=True)
                    event = {"exit": status, "cmd": ["example"]}
                    args = (self.root, "bad", layout, "sig", lambda: [],
                            lambda log: event, "mismatch")
                    with self.assertRaises(ValueError):
                        record_step(*args)
                    self.assertFalse(path.exists())
                    save(path, {layout.signature: "sig", layout.hashes: {}, layout.execution: event})
                    with self.assertRaises(ValueError):
                        record_step(*args)

    def test_rejects_broken_execution_even_when_hashes_match(self):
        self.run_workflow()
        path = self.root / 'receipts/sparse.json'
        original = load(path)
        for step in (None, {}, {"cmd": ["arg"]}, {"exit": 13}, {"exit": False}):
            save(path, dict(original, step=step))
            with self.subTest(step=step), self.assertRaises(ValueError):
                self.run_workflow()
        del original["step"]
        save(path, original)
        with self.assertRaises(ValueError):
            self.run_workflow()

    def test_no_edit_still_needs_successful_structure(self):
        with self.assertRaisesRegex(ValueError, "failed structure"):
            self.check_structure(status=13)

    def test_failed_viewer_is_not_reusable(self):
        with self.assertRaisesRegex(ValueError, "failed viewer"):
            self.check_structure(browse=False)
