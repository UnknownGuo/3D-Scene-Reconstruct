"""End-to-end survey diagnostics on made-up in-split frames, no images or GPUs."""
import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np

from coreio import fingerprint, load, save, sha
from diagnose_gaps import check
from gap_survey import run
from gap_results import summarize, assess
from paired import associate


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.path / "local_recovery"
        rows = [dict(name=name, role="model", camera=0) for name in ["x", "y", "z"]]
        rows.append(dict(name="excluded", role="check", camera=0))
        self.source = dict(digest=fingerprint(rows), files=rows)
        self.model = dict(source=self.source["digest"], registered=2, total=3, missing=["x"])
        save(self.path / "source.json", self.source)
        save(self.path / "alignment.json", {})
        save(self.path / "models.json", self.model)
        self.primary = sha(self.path / "models.json")

    def test_missing_list_may_only_be_empty_for_a_complete_frame_ledger(self):
        p = self.path / "models.json"
        for changes in [dict(registered=2), dict(registered=3, total=4), dict(registered=3.0),
                        dict(registered=True), dict(registered=-1)]:
            save(p, dict(self.model, missing=[], **changes))
            with self.subTest(change=changes), self.assertRaises(ValueError):
                check(self.path)
        save(p, dict(self.model, registered=3, missing=[]))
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

    def create(self):
        for side, tag in ((900, "a"), (1200, "b")):
            plan=dict(source=self.source["digest"], aligned=sha(self.path / "alignment.json"),
                      clusters=[dict(camera=0, targets=["x"], references=["y","z"])],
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
                            transform=dict(anchors=10,ok=True,center=dict(p90=.2),angle=dict(p90=.8)),
                            observations=[dict(name="x",resolved=True,supported=True,points=80,
                                               spread=.1,C=[0,0,0],R=np.eye(3))])
                results = {"1":case} if positive else {}
                body = dict(usable=["x"] if positive else [], missing=["x"],
                            registered=2, main_hash=self.primary)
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


class IdentityTies(unittest.TestCase):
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
