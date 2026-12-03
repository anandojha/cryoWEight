"""Unit tests for the shared float64 EM solver and parity with cryoER_core PyTorch EM."""

import unittest

import numpy as np
import torch

from cryoweight.likelihood import cryoER_core as core
from cryoweight.likelihood.em import run_em_weights, weighted_ess


class TestExpectationMaximization(unittest.TestCase):
    def test_matches_pytorch_cryoer_em(self):
        rng = np.random.default_rng(7)
        ll = rng.normal(loc=-50.0, scale=2.5, size=(120, 12))
        w_np, info = run_em_weights(ll, max_iterations=5000, fw_tol=1e-6)
        log_w_t, _ = core.expectation_maximization_weights(
            torch.from_numpy(ll.astype(np.float64)), num_iterations=2000
        )
        w_t = torch.exp(log_w_t).numpy()
        self.assertTrue(np.allclose(w_np, w_t, atol=1e-4))
        self.assertAlmostEqual(float(w_np.sum()), 1.0, places=10)
        self.assertGreaterEqual(info["ll_gain_over_uniform"], -1e-10)
        self.assertLess(info["frank_wolfe_gap"], 1e-5)

    def test_shift_invariance_and_collapse(self):
        ll = np.full((50, 4), -4000.0, dtype=np.float64)
        ll[:, 2] = -3950.0
        w, info = run_em_weights(ll, max_iterations=1000, fw_tol=1e-6)
        self.assertGreater(w[2], 0.999999)
        self.assertAlmostEqual(info["ess"], 1.0, places=3)
        self.assertAlmostEqual(weighted_ess(w), info["ess"], places=10)

    def test_uniform_on_identical_columns(self):
        ll = np.full((30, 5), -10.0)
        w, info = run_em_weights(ll, max_iterations=100, fw_tol=1e-6)
        self.assertTrue(np.allclose(w, np.full(5, 0.2), atol=1e-10))
        self.assertAlmostEqual(info["ess"], 5.0, places=8)
        self.assertEqual(info["em_iterations_run"], 1)

    def test_rejects_nonfinite_matrix(self):
        ll = np.zeros((10, 3))
        ll[0, 1] = np.nan
        with self.assertRaises(ValueError):
            run_em_weights(ll)


if __name__ == "__main__":
    unittest.main()
