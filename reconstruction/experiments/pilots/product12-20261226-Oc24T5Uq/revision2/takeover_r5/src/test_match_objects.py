import unittest
from shapely.geometry import box, mapping
from match_objects import score, match


def ref(name, polygon):
    return dict(id=name, footprint=mapping(polygon), assessable=True)


def obj(name, polygon, fallback=False):
    return dict(id=name, footprint=mapping(polygon), in_frozen_assessable_domain=True,
                geometry_pass=True, automatically_generated=True, fallback=fallback, anomaly=False)


class RosterTests(unittest.TestCase):
    def test_one_to_one_repeated_predictions(self):
        pin = box(0,0,2,2)
        got = score([ref("reference", pin)], [obj("one", pin), obj("two", pin)])
        self.assertEqual(got["recall"], 1.)
        self.assertEqual(got["precision"], .5)
        self.assertEqual(got["false_positive"], 1)

    def test_split_and_failed_fit_stay_in_denominator(self):
        references = [ref("a", box(0,0,2,2)), ref("b", box(5,0,7,2))]
        got = score(references, [obj("first", box(0,0,1,2), True), obj("second", box(1,0,2,2))])
        self.assertEqual((got["missed"], got["false_positive"]), (1,1))
        self.assertEqual(got["geometry_denominator"], 2)
        self.assertEqual(got["automatic_recovery_rate"]+got["direct_automatic_rate"], .5)

    def test_uncertain_reference_never_counts_as_correct(self):
        certain = ref("certain", box(0,0,2,2))
        unclear = dict(ref("unclear", box(3,0,4,2)), assessable=False)
        result = score([certain, unclear], [])
        self.assertEqual(result["unassessable_fraction"], .5)
        self.assertEqual(result["geometry_rate"], 0.)
        self.assertIsNone(result["precision"])

    def test_center_uses_global_cardinality_before_distance(self):
        refs = [dict(id="a", center_xy=[0,0]), dict(id="b", center_xy=[.8,0])]
        out = [dict(id="1", center_xy=[.2,0]), dict(id="2", center_xy=[-.4,0])]
        result = match(refs, out, .7)
        self.assertEqual([(a["id"],b["id"]) for a,b in result],[("a","2"),("b","1")])

    def test_disallow_duplicate_ids(self):
        patch = box(0,0,1,1)
        with self.assertRaises(ValueError):
            score([ref("a", patch), ref("a", patch)],[obj("b", patch)])


if __name__ == "__main__":
    unittest.main()
