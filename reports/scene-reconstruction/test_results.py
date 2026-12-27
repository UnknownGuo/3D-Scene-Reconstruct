"""Offline checks for the published aggregates, not a geometry acceptance suite."""
from collections import Counter
import csv
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent


def records(name):
    path = ROOT / name
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


class Snapshot(unittest.TestCase):
    def setUp(self):
        path = ROOT / "results.json"
        self.assertTrue(path.is_file(), "missing public measurement ledger")
        self.data = json.loads(path.read_text(encoding="utf-8"))

    def test_site_totals(self):
        rows = records("sites.csv")
        self.assertEqual(len(rows), 7)
        self.assertEqual(len({r["scene"] for r in rows}), 7)
        for key, expected in self.data["totals"].items():
            self.assertEqual(sum(int(r[key]) for r in rows), expected, key)
        for row in rows:
            self.assertEqual(int(row["r3_crowns"]) + int(row["old_shape"]), int(row["trees"]))
            self.assertEqual(int(row["r3_crowns"]) - int(row["d5_natural"]), int(row["changed_crowns"]))
            self.assertLessEqual(int(row["aligned"]), int(row["lamps"]))
            self.assertEqual(row["status"], "HOLD")
        self.assertEqual(self.data["accepted"], 0)
        self.assertEqual(self.data["transfer"], "NOT_TESTED")

    def test_rf_counts_per_scene(self):
        sites = records("sites.csv")
        rows = records("rf-status.csv")
        actual = Counter((r["scene"], r["cohort"]) for r in rows)
        expected = Counter({
            (r["scene"], cohort): int(r["rf_" + cohort])
            for r in sites for cohort in ("fixed", "added")
        })
        self.assertEqual(actual, expected)

    def test_rf_reference_is_not_shared(self):
        rows = records("rf-status.csv")
        self.assertEqual(len(rows), 981)
        self.assertEqual(len({r["index"] for r in rows}), len(rows))
        self.assertEqual(Counter(r["cohort"] for r in rows), {"fixed": 939, "added": 42})
        for cohort, n, either, both in [("fixed", 939, 48, 38), ("added", 42, 3, 2), ("combined", 981, 51, 40)]:
            group = [r for r in rows if cohort == "combined" or r["cohort"] == cohort]
            self.assertEqual(len(group), n)
            counts = Counter()
            for r in group:
                old = r["cohort"] == "fixed"
                self.assertEqual(r["reference"], "control7.parent" if old else "native11.welded")
                lost = 0
                for seed in ("42", "73"):
                    ref, after = (int(r[f"{col}_{seed}"]) for col in ("reference", "native"))
                    self.assertIn(ref, (0, 1))
                    self.assertIn(after, (0, 1))
                    self.assertEqual(r[f"d5_{seed}"], str(after) if old else "")
                    lost += ref > after
                    counts[seed] += ref > after
                    counts["gain" + seed] += after > ref
                    counts["ref" + seed] += ref
                    counts["hit" + seed] += after
                counts["both"] += lost == 2
                counts["either"] += lost > 0
            self.assertEqual((counts["either"], counts["both"]), (either, both))
            self.assertEqual(self.data["rf"][cohort], {"n": n, "once_or_more": either, "both": both})
            if cohort != "combined":
                for seed in ("42", "73"):
                    recorded = self.data["seeds"][cohort][seed]
                    self.assertEqual([counts[k+seed] for k in ("ref", "hit", "", "gain")], recorded)

    def test_registered_views_and_replay(self):
        views = records("terrain.csv")
        self.assertEqual(len(views), 5)
        self.assertEqual(len({r["scene"] for r in views}), 2)
        failures = {r["case"] for r in views if not (
            float(r["peak_r3"]) < float(r["peak_d5"]) and float(r["own_r3"]) < float(r["own_d5"]))}
        self.assertEqual(failures, {"car", "riser", "shoal"})
        ray = self.data["background_rays"]
        self.assertEqual(ray["dual_before"] - ray["dual_cleared"] + ray["new_dual"], ray["dual_after"])
        cache = self.data["cache"]
        self.assertEqual(sum(cache["stages"].values()), cache["tickets"])
        self.assertEqual(sum(cache["per_scene"].values()), 693)
        self.assertTrue(cache["corrupted_answer_rejected"])
        self.assertEqual(self.data["trunk_subset"]["integrated"], False)
        self.assertEqual(self.data["trunk_subset"]["new_conflicts_vs_d5"], 2)

    def test_distinct_historical_cohorts(self):
        prev = json.loads((ROOT / "earlier.json").read_text(encoding="utf-8"))
        self.assertFalse(prev["building_dev"]["independent_acceptance"])
        self.assertEqual(sum(prev["detail_dev"]["bins"].values()), prev["detail_dev"]["n"])
        self.assertFalse(prev["refinement4"]["formal"])
        self.assertEqual(sum(prev["refinement4"]["status"].values()), prev["refinement4"]["verified"]["buildings"])
        for cohort in ("shared_five", "all_six_g2_g3"):
            for stats in prev["ablation6"][cohort].values():
                hits = 2 * stats["tp"]
                self.assertAlmostEqual(hits / (hits + stats["fp"] + stats["fn"]), stats["f1"])


if __name__ == "__main__":
    unittest.main()
