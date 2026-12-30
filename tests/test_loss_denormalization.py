import unittest

import numpy as np
import torch

from models.loss import SmoothnessRegularizedLoss, DEFAULT_GRID_TAUS


def _surface(iv_by_tau):
    """(1, 1, 7, 7) surface where each tau row has a constant IV."""
    return torch.tensor(iv_by_tau, dtype=torch.float32).view(1, 1, 7, 1).repeat(1, 1, 1, 7)


class TestCalendarPenaltyDenormalization(unittest.TestCase):
    MEAN, STD = 0.30, 0.15

    def _loss(self, iv, **kw):
        crit = SmoothnessRegularizedLoss(
            lambda_strike=0.0, lambda_expiry=0.0, lambda_calendar=1.0, **kw
        )
        iv = iv.float()
        z = (iv - kw.get("norm_mean", 0.0)) / kw.get("norm_std", 1.0)
        _, m = crit(z, z)  # MSE is zero; isolate the calendar term
        return m["calendar_loss"]

    def test_violating_surface_is_penalized_in_normalized_space(self):
        # Flat IV: total variance sigma^2*tau is increasing in tau -> compliant.
        ok = _surface([0.2] * 7)
        # Steeply falling IV makes total variance fall between maturities -> violation.
        bad = _surface([0.9, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1])
        kw = dict(norm_mean=self.MEAN, norm_std=self.STD)
        self.assertEqual(self._loss(ok, **kw), 0.0)
        self.assertGreater(self._loss(bad, **kw), 0.0)

    def test_matches_raw_iv_penalty(self):
        bad = _surface([0.9, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1])
        w = bad ** 2 * torch.from_numpy(DEFAULT_GRID_TAUS).float().view(1, 1, -1, 1)
        expected = torch.relu(w[:, :, :-1] - w[:, :, 1:]).pow(2).mean().item()
        got = self._loss(bad, norm_mean=self.MEAN, norm_std=self.STD)
        self.assertAlmostEqual(got, expected, places=6)

    def test_regression_zscored_values_gave_wrong_answer(self):
        # Compliant raw surface whose z-scores are negative: squaring z-scores
        # (the old bug) reverses the ordering and reports a spurious violation.
        # IV rises towards the mean, so z**2 falls to zero faster than tau grows.
        ok = _surface([0.05, 0.10, 0.15, 0.20, 0.25, 0.28, 0.30])
        self.assertEqual(self._loss(ok, norm_mean=self.MEAN, norm_std=self.STD), 0.0)
        z = (ok - self.MEAN) / self.STD
        old = SmoothnessRegularizedLoss(lambda_strike=0, lambda_expiry=0, lambda_calendar=1.0)
        self.assertGreater(old(z, z)[1]["calendar_loss"], 0.0)


if __name__ == "__main__":
    unittest.main()
