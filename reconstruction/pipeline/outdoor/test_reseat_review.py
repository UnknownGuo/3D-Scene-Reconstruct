"""Wheel review must reflect the pose that actually survived placement."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from coreio import load, save
import transport


class ReseatReview(unittest.TestCase):
    def setUp(self):
        self.car = dict(
            id="car", status="review", center=[12., 12.], R=np.eye(3).tolist(),
            template=next(iter(transport.CHOICES)), yaw=0., bottom=0., top=1.,
            wheel_source=[1] * 4, residual=[-0.19, 0.19, 0., 0.],
            review=["wheel height", "type or contact unverified"],
        )

    def reseat(self, *, high=None, blocked=False, residual=(0., 0., 0., 0.)):
        shape = (48, 48)
        land = dict(h=np.zeros(shape), src=np.ones(shape), cls=np.full(shape, 2), w=np.zeros(shape))
        offers = []
        if high is not None:
            offers.append(dict(
                center=np.array([12.04, 12.]), R=np.eye(3), yaw=0., bottom=0., high=high,
                slope=[0., 0.], original=[0., 0.], target=[0., 0., 0.],
                wheel_source=[1] * 4, residual=residual,
            ))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "vehicles.json", [self.car])
            save(root / "rigid.json", [])
            with (patch.object(transport, "baseline", return_value=root),
                  patch.object(transport, "target", return_value=root),
                  patch.object(transport, "candidate", return_value=offers)):
                transport.reseat("synthetic", land, np.full(shape, blocked))
            changes = load(root / "settlement.json")["changes"]
            self.assertEqual(len(changes), int(bool(offers) and not blocked))
            return load(root / "vehicles.pose.json")[0]

    def test_no_offer_or_rejected_offer_preserves_reason(self):
        for high in (None, 0.01):
            with self.subTest(high=high):
                result = self.reseat(high=high, blocked=True)
                self.assertEqual(result["residual"], self.car["residual"])
                self.assertEqual(result["review"], self.car["review"])

    def test_no_offer_does_not_overrule_prior_diagonal_check(self):
        self.car["residual"] = [0.] * 4
        self.assertIn("wheel height", self.reseat()["review"])

    def test_high_residual_missing_reason_requires_review(self):
        self.car.update(status="main", review=[])
        result = self.reseat()
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["review"], ["wheel height"])

    def test_accepted_pose_clears_only_verified_reason(self):
        result = self.reseat(high=0.01)
        self.assertEqual(result["review"], ["type or contact unverified"])
        self.assertEqual(result["status"], "review")

    def test_uses_existing_contact_limit(self):
        with patch.dict(transport.CFG["road"], contact_m=0.005):
            self.assertIn("wheel height", self.reseat(high=0.01)["review"])

    def test_incomplete_contact_or_failed_diagonal_keeps_reason(self):
        for high, residual in ((0.01, [0.] * 3), (0.19, [0.] * 4)):
            with self.subTest(high=high):
                result = self.reseat(high=high, residual=residual)
                self.assertEqual(result["review"], self.car["review"])


if __name__ == "__main__":
    unittest.main()
