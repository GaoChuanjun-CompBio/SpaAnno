"""Small deterministic contract tests. No project data or external network."""
import unittest
import numpy as np
from scipy import sparse
from spaanno.annotation.prevalence import choose_calibration, mean_profiles, expression_calibration


class PriorTests(unittest.TestCase):
    def test_quota_policy(self):
        self.assertEqual(choose_calibration([250, 250, 5])["mode"], "expression")
        self.assertEqual(choose_calibration([1502, 1150, 200])["mode"], "frequency")
        self.assertEqual(choose_calibration([22, 22, 10])["mode"], "frequency")
        self.assertEqual(choose_calibration([25, 25, 25])["mode"], "expression")
        self.assertEqual(choose_calibration([150, 150], "frequency")["mode"], "frequency")
        self.assertEqual(choose_calibration([220, 144], "expression")["mode"], "expression")
        for bad in ([0, 13], [2.5, 9], [np.nan, 1], [2, np.inf], [4]):
            with self.assertRaises(ValueError):
                choose_calibration(bad)

    def test_counts_and_soft_calibration(self):
        ref = np.array([[1, 8], [9, 0], [7, 2]])
        labels = np.array(["b", "a", "a"])
        mu = mean_profiles(sparse.csr_matrix(ref), labels)
        np.testing.assert_allclose(mu, [[8, 1], [1, 8]])
        np.testing.assert_allclose(mean_profiles(ref, labels), mu)
        p = np.array([[.8, .2], [.3, .7], [.99, .01]])
        q = p @ mu
        b, info = expression_calibration(p, mu, sparse.csr_matrix(q))
        np.testing.assert_allclose(b, p)
        self.assertEqual(info["power"], 1.)
        self.assertEqual(info["tail_parameter"], 0.)
        q = p**1.45 @ mu
        b, info = expression_calibration(p, mu, q)
        self.assertGreater(info["power"], 1.)
        self.assertTrue((b > 0.).all())
        np.testing.assert_allclose(b.sum(1), 1.)
        np.testing.assert_allclose(b, expression_calibration(p[::-1], mu, q[::-1]*22)[0][::-1])
        with self.assertRaises(ValueError):
            expression_calibration(p, mu, np.zeros_like(q))
