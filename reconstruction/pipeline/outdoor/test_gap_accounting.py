"""End-to-end survey diagnostics on made-up in-split frames, no images or GPUs."""
import itertools
import tempfile
import json
from unittest.mock import patch
import guided
import global_diagnostic
import unittest
from pathlib import Path
import numpy as np

from coreio import fingerprint, load, save, sha
from diagnose_gaps import check
from gap_survey import run
from gap_results import summarize, assess
from paired import associate
from test_job_fixtures import write_metric


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.path / "local_recovery"
        rows = [dict(name=name, role="model", camera=0) for name in ["x", "y", "z"]]
        rows.append(dict(name="excluded", role="check", camera=0))
        self.source = dict(digest=fingerprint(rows), files=rows)
        self.model = dict(source=self.source["digest"], registered=2, total=3, missing=["x"], index=0, model_counts={"0":2})
        save(self.path / "source.json", self.source)
        save(self.path / "alignment.json", {})
        save(self.path / "models.json", self.model)
        self.primary = sha(self.path / "models.json")
        write_metric(self.path, ["y", "z"])

    def test_missing_list_may_only_be_empty_for_a_complete_frame_ledger(self):
        p = self.path / "models.json"
        for changes in [dict(registered=2), dict(registered=3, total=4), dict(registered=3.0),
                        dict(registered=True), dict(registered=-1)]:
            save(p, dict(self.model, missing=[], **changes))
            with self.subTest(change=changes), self.assertRaises(ValueError):
                check(self.path)
        save(p, dict(self.model, registered=3, missing=[], model_counts={"0":3}))
        write_metric(self.path, ["x", "y", "z"])
        check(self.path)
        record=load(self.path / "diagnostics/gaps.json")
        self.assertEqual((record["registered"], record["total"], record["count"]), (3, 3, 0))
        self.assertEqual(record["source"], self.source["digest"])

    def test_empty_plan_round_trips_and_keeps_entire_missing_denominator(self):
        run(self.path, "local")
        metrics, found = assess(self.folder, "local", self.primary, ["x"])
        self.assertEqual(found, {})
        self.assertEqual(metrics["diagnostic"], 0)
        self.assertEqual(metrics["unplanned"], ["x"])
        self.assertEqual(metrics["status"], "no_eligible_reference_group")
        self.assertEqual(sha(self.path / "models.json"), self.primary)

    def test_empty_missing_list_must_match_model_and_alignment(self):
        p = self.path / "models.json"
        for case in ("count", "alignment", "identities"):
            record = dict(self.model, missing=[], registered=3, model_counts={"0":3})
            if case == "count":
                record.update(model_counts={"0":2})
            save(p, record)
            write_metric(self.path, ["y", "z", "excluded" if case == "identities" else "x"])
            if case == "alignment":
                alignment = self.path / "alignment.json"
                save(alignment, dict(load(alignment), model_sha="other"))
            for reader in (check, lambda root: run(root, "empty_"+case)):
                with self.subTest(case=case, reader=reader), self.assertRaises(ValueError):
                    reader(self.path)

    def test_derived_runs_preserve_plan_status(self):
        run(self.path, "local")
        guided.check(self.path, "local", "guided", [3.,27,.8,.7])
        global_diagnostic.run_diagnostic(self.path, "local", "guided", "global")
        for label in ("local", "guided", "global"):
            record, _ = assess(self.folder, label, self.primary, ["x"])
            with self.subTest(label=label):
                self.assertEqual(record["status"], "no_eligible_reference_group")
                self.assertEqual(record["unplanned"], ["x"])
                self.assertEqual(record["binding"], "verified")
        cfg = self.folder / "local/summary.json"
        orig = load(cfg)
        for remove in ("planned", "unplanned", "status"):
            save(cfg, {k:v for k,v in orig.items() if k != remove})
            with self.subTest(remove=remove), self.assertRaises(ValueError):
                assess(self.folder, "local", self.primary, ["x"])
        save(cfg, dict(orig, status="no_gaps"))
        with self.assertRaises(ValueError):
            assess(self.folder, "local", self.primary, ["x"])

    def test_derived_runs_reject_inconsistent_registration(self):
        run(self.path, "l")
        guided.check(self.path, "l", "g", [3.,27,.8,.7])
        save(self.path / "models.json", dict(self.model, registered=999, total=999,
                                             missing=["x","x","excluded"]))
        for reader in (lambda: guided.check(self.path, "l", "g2", [3.,27,.8,.7]),
                       lambda: global_diagnostic.run_diagnostic(self.path, "l", "g", "b")):
            with self.subTest(line=reader.__code__.co_firstlineno), self.assertRaises(ValueError):
                reader()

    def create(self):
        refs = [f"r{i}" for i in range(8)]
        rows = [dict(name=name, role="model", camera=0) for name in refs+["x"]]
        self.source = dict(digest=fingerprint(rows), files=rows)
        save(self.path / "source.json", self.source)
        save(self.path / "models.json", dict(source=self.source["digest"], registered=8, total=9,
                                             missing=["x"], index=0, model_counts={"0":8}))
        self.primary = sha(self.path / "models.json")
        write_metric(self.path, refs)
        for side, tag in ((900, "a"), (1200, "b")):
            plan=dict(source=self.source["digest"], aligned=sha(self.path / "alignment.json"),
                      clusters=[dict(camera=0, targets=["x"], references=refs)],
                      side=side, features=11000, program="local", policy="same")
            root = self.folder / (tag+"-local")
            save(root / "plan.json", plan)
            orig = sha(root / "plan.json")
            guided = self.folder / (tag+"-guide") / "input.json"
            save(guided, dict(source=orig, program="guided", protocol="same", matcher="test",
                              params=[3., 27, .8, .7]))
            save(self.folder / (tag+"-global") / "input.json",
                 dict(source=orig, algorithm="global", graph=sha(guided), program="global",
                      protocols=["same", "other"]))
            for method in ["local", "guide", "global"]:
                folder = self.folder / (tag+"-"+method)
                positive = (tag=="a" and method!="global")
                case = dict(mean_reprojection_px=1.,
                            registered=9, points=80,
                            transform=dict(anchors=8,tests=2,fitted=6,test_ids=refs[::4],ok=True,
                                           center=dict(p90=.2,n=2),angle=dict(p90=.8,n=2)),
                            observations=[dict(name="x",resolved=True,supported=True,points=80,
                                               spread=.1,C=[0,0,0],R=np.eye(3))])
                results = {"1":case} if positive else {}
                body = dict(usable=["x"] if positive else [], missing=["x"],
                            registered=8, main_hash=self.primary)
                if method=="local":
                    body.update(episodes=[dict(targets=["x"],results=results)])
                else:
                    body.update(results=[results])
                save(folder/"summary.json",body)
        return [["a-local","a-guide","a-global"], ["b-local","b-guide","b-global"]]

    def test_every_method_compared_once_independent_of_argument_order(self):
        a,b=self.create()
        expected=None
        for one,two in zip(itertools.permutations(a),reversed(list(itertools.permutations(b)))):
            summarize(self.path,one,two)
            result=load(self.path/"diagnostics/local_check.json")
            if expected is None:
                expected=result
            self.assertEqual(result,expected)
        pairs=result["comparisons"]
        self.assertEqual([r["only_a"] for r in pairs],[["x"],["x"],[]])
        self.assertEqual(result["comparison"]["only_a"],["x","x"])
        self.assertEqual(result["comparison"]["pairs"],3)
        self.assertEqual(result["legacy_global"]["only_a"],[])
        self.assertEqual(sha(self.path / "models.json"), self.primary)

    def test_first_two_rounds_disappear_under_last_pair_only(self):
        a,b=self.create()
        summarize(self.path,a,b)
        report=load(self.path/"diagnostics/local_check.json")
        self.assertEqual(report["comparison"]["only_a"],["x","x"])

    def test_crossed_guidance_and_incomplete_summaries_rejected(self):
        a,b=self.create()
        for bad in ([a[0],a[0],a[2]], [a[0],b[1],a[2]], [a[0],a[1],b[2]]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                summarize(self.path,bad,b)
        for path,changes in [
            ("a-guide/input.json", dict(params=[1.])),
            ("b-global/input.json", dict(graph="other")),
            ("a-global/summary.json",dict(registered=True)),
            ("b-guide/summary.json",dict(results=[])),
            ("b-local/summary.json",dict(episodes=[dict(targets=["excluded"],results={})])),
        ]:
            file=self.folder/path
            state=load(file)
            save(file,dict(state,**changes))
            with self.subTest(path=path), self.assertRaises(ValueError):
                summarize(self.path,a,b)
            save(file,state)


    def test_crossed_provenance_without_overlapping_labels(self):
        a, b = self.create()
        for i in (1, 2):
            x, y = list(a), list(b)
            x[i], y[i] = y[i], x[i]
            with self.subTest(method=i), self.assertRaisesRegex(ValueError, "different recovery inputs"):
                summarize(self.path, x, y)

    def test_unilateral_poses_and_transform_require_real_support(self):
        a, b = self.create()
        f = self.folder / "a-guide/summary.json"
        original = f.read_bytes()
        for bad in ("ok", "resolved", "supported", "C", "R", "short", "reflected", "NaN",
                    "anchors", "wrong_test", "foreign", "no_hold", "point_type", "registration"):
            q = json.loads(original)
            case = q["results"][0]["1"]
            info, pose = case["transform"], case["observations"][0]
            if bad in ("C", "R"):
                del pose[bad]
            elif bad in ("resolved", "supported"):
                pose[bad] = "false"
            elif bad == "ok":
                info[bad] = "false"
            elif bad == "short":
                pose["C"] = [1,2]
            elif bad == "reflected":
                pose["R"][2][2] = -1
            elif bad == "NaN":
                pose["C"][0] = float("nan")
            elif bad == "anchors":
                info["anchors"] = 10
            elif bad == "wrong_test":
                info["test_ids"] = ["r0", "r1"]
            elif bad == "foreign":
                info["test_ids"] = ["r0", "other"]
            elif bad == "no_hold":
                info.update(tests=0, test_ids=[])
            elif bad == "point_type":
                pose["points"] = 81.
            elif bad == "registration":
                case["registered"] = 8
            f.write_text(json.dumps(q))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize(self.path, a, b)
        f.write_bytes(original)
        summarize(self.path, a, b)

    def test_six_config_hashes_do_not_authorize_invented_outputs(self):
        a, b = self.create()
        for key in a + b:
            d = self.folder / key
            cfg = d / ("plan.json" if key.endswith("local") else "input.json")
            save(d/"summary.json", dict(load(d/"summary.json"), input_hash=sha(cfg),
                 status="complete", planned=["x"], unplanned=[]))
        with self.assertRaises(ValueError):
            summarize(self.path, a, b)


class IdentityTies(unittest.TestCase):
    def test_reject_bad_centers_and_origins(self):
        def row(v):
            return dict(id="a", cls="vehicle", status="confirmed", center=v)
        for bad in ([3], [3,np.nan], [np.inf,3], [False,2], ["1",2], [[1,2]]):
            for which in ("center", "origin"):
                with self.subTest(bad=bad, which=which), self.assertRaises(ValueError):
                    associate("vehicle", [row(bad if which == "center" else [3,3])],
                              [row([3,3])], bad if which == "origin" else [0,0], [0,0])

    def test_row_order_is_not_a_tie_breaker(self):
        def row(key):
            return dict(id=key, cls="vehicle", status="confirmed", center=[0.,0.])
        for a in itertools.permutations([row("B"),row("A")]):
            for b in itertools.permutations([row("D"),row("C")]):
                result=associate("vehicle",a,b,[0,0],[0,0])
                pairs=[(r["original"],r["variant"]) for r in result["pairs"]]
                with self.subTest(pairs=pairs):
                    self.assertEqual(pairs,[("A","C"),("B","D")])

    def test_strictly_closer_partner_wins_even_for_small_differences(self):
        def row(key,x):
            return dict(id=key,cls="vehicle",status="confirmed",center=[x,0])
        result=associate("vehicle",[row("A",0),row("B",1e-8)],
                         [row("C",1e-8),row("D",0),row("E",10)],[0,0],[0,0])
        self.assertEqual([(r["original"],r["variant"]) for r in result["pairs"]],
                         [("A","D"),("B","C")])
        self.assertEqual(result["unpaired_variant"],["E"])


class DiagnosticRuns(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.path = root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = root / "local_recovery"
        self.names = names = [f"F{i:06d}.JPG" for i in range(9)]
        (root / "photos").mkdir()
        rows = []
        texture = np.random.default_rng(73).integers(0, 256, (192,256), dtype=np.uint8)
        for i, name in enumerate(names):
            photo = root / "photos" / name
            Image.fromarray(np.roll(texture, (i//3, i%3), axis=(0,1))).save(photo)
            rows.append(dict(name=name, role="model", camera=0, w=256, h=192, x=(2-i)%3, y=i//3,
                             z=40, dt=f"2026:01:01 00:00:0{i}", gimbal_pitch=-90, gimbal_yaw=0,
                             rel_alt=40, sha256=sha(photo)))
        save(root / "source.json", dict(digest=fingerprint(rows), files=rows))
        save(root / "models.json", dict(source=fingerprint(rows), registered=8, total=9,
             missing=names[-1:], index=0, model_counts={"0":8}))
        write_metric(root, names[:-1])
        self.primary = sha(root / "models.json")

    def extract(self, db, folder, **kwargs):
        from contextlib import closing
        import sqlite3
        with closing(sqlite3.connect(db)) as c:
            c.executescript("""
                CREATE TABLE images(image_id INTEGER,name TEXT);
                CREATE TABLE keypoints(image_id INTEGER,rows INTEGER,cols INTEGER,data BLOB);
                CREATE TABLE descriptors(image_id INTEGER,rows INTEGER,cols INTEGER,data BLOB);
                CREATE TABLE two_view_geometries(pair_id INTEGER,rows INTEGER);
            """)
            for i, name in enumerate(self.names, 1):
                c.execute("INSERT INTO images VALUES (?,?)", (i,name))
                c.execute("INSERT INTO keypoints VALUES (?,0,6,x'')", (i,))
                c.execute("INSERT INTO descriptors VALUES (?,0,128,x'')", (i,))
            c.commit()

    def setup_run(self):
        self.extractor = self.enterContext(patch.object(guided.pc, "extract_features", side_effect=self.extract))
        self.enterContext(patch.object(guided.pc, "match_exhaustive"))
        self.solver = self.enterContext(patch.object(guided.pc, "incremental_mapping", return_value={}))
        run(self.path, "base")
        return self.folder / "base/g000"

    def test_diagnostic_nonempty_reopens_physical_names(self):
        self.extract(self.path / "matches.db", None)
        check(self.path)
        d = load(self.path / "diagnostics/gaps.json")
        self.assertEqual((d["count"], d["registered"], d["total"]), (1,8,9))
        self.assertEqual(d["rows"][0]["name"], self.names[-1])
        self.assertEqual(d["rows"][0]["pose"]["status"], "too_few")
        (self.path/"metric/images.txt").write_bytes(b"")
        with self.assertRaises(ValueError):
            check(self.path)

    def test_orphaned_runs_are_not_signed(self):
        self.setup_run()
        for label in ("new", "guide"):
            tile = self.folder / label / "g000"
            for name in ("features", "pairs", "local", "verified", "models"):
                save(tile / (name + ".json"), {})
            with self.subTest(label=label), self.assertRaises(ValueError):
                if label == "new":
                    run(self.path, label)
                else:
                    guided.check(self.path, "base", label, [3.,27,.8,.7])
            with self.subTest(label=label):
                self.assertFalse((tile.parent / "summary.json").exists())

    def test_resume_requires_all_local_products_under_original_config(self):
        tile = self.setup_run()
        summary = tile.parent / "summary.json"
        body = summary.read_bytes()
        summary.unlink()  # interruption after group commit, before summary publication
        run(self.path, "base")
        self.assertEqual(body, summary.read_bytes())
        self.extractor.assert_called_once()
        self.solver.assert_called_once()
        for name in ("features.db", "features.json", "pairs.json", "local.json", "receipt.json"):
            p = tile / name
            original = p.read_bytes()
            if name == "features.db":
                p.unlink()
            else:
                p.write_text('{"0":{"observations":[]}}')
            for call in (lambda: run(self.path, "base"),
                         lambda: assess(self.folder, "base", self.primary, self.names[-1:])):
                with self.subTest(path=name, line=call.__code__.co_firstlineno), self.assertRaises(ValueError):
                    call()
            p.write_bytes(original)
            summary.write_bytes(body)
        with self.assertRaises(ValueError):
            run(self.path, "base", side=1200)
        self.assertEqual(self.primary, sha(self.path / "models.json"))

    def test_zero_solution_is_separate_from_an_empty_plan(self):
        tile = self.setup_run()
        result = load(tile.parent / "summary.json")
        self.assertEqual(result.get("component_counts"), [0])
        self.assertEqual(result["usable"], [])
        self.assertEqual(result["planned"], self.names[-1:])

    def test_unsigned_group_and_dirty_database_require_separate_run(self):
        tile = self.setup_run()
        wal = tile / "features.db-wal"
        wal.write_bytes(b"uncommitted")
        with self.assertRaisesRegex(ValueError, "incomplete diagnostic database"):
            run(self.path, "base")
        wal.unlink()
        (tile / "receipt.json").unlink()
        with self.assertRaisesRegex(ValueError, "unverified diagnostic products"):
            run(self.path, "base")
        self.assertFalse((tile / "receipt.json").exists())

    def test_reject_extra_models_and_changed_input_bytes(self):
        tile = self.setup_run()
        extra = tile / "sparse/0"
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, "sparse component ledger"):
            run(self.path, "base")
        extra.rmdir()
        (self.path / "photos" / self.names[-1]).write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "changed diagnostic images"):
            run(self.path, "base")

    def test_change_during_local_mapping_never_publishes(self):
        self.enterContext(patch.object(guided.pc, "extract_features", side_effect=self.extract))
        self.enterContext(patch.object(guided.pc, "match_exhaustive"))
        def drift(*args):
            save(self.path / "alignment.json", {})
            return {}
        self.enterContext(patch.object(guided.pc, "incremental_mapping", side_effect=drift))
        with self.assertRaises(ValueError):
            run(self.path, "base")
        self.assertFalse((self.folder / "base/summary.json").exists())

    def test_damaged_sqlite_is_a_rejected_diagnostic(self):
        tile = self.setup_run()
        (tile / "features.db").write_bytes(b"truncated sqlite")
        with self.assertRaisesRegex(ValueError, "invalid diagnostic database"):
            run(self.path, "base")
        self.assertEqual(sha(self.path/"models.json"), self.primary)

    def test_unresolved_target_cannot_be_supported(self):
        from scene_pipeline.diagnostic_pose import component
        group = dict(targets=["target"], references=["ref"])
        state = dict(name="target", resolved=False, supported=False)
        value = dict(transform=dict(anchors=1, ok=False), observations=[state],
                     mean_reprojection_px=0., registered=1)
        self.assertEqual(component(value, ["target"], group), [])
        state["supported"] = True
        with self.assertRaisesRegex(ValueError, "unresolved diagnostic pose"):
            component(value, ["target"], group)
