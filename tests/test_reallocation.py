"""Location adjustment safeguards under incomplete measurement."""
import unittest
import numpy as np
from scipy import sparse
from spaanno.annotation.prevalence import refine_prevalence


class Reallocation(unittest.TestCase):
    def test_preserves_margins_and_cannot_use_labels(self):
        rng = np.random.default_rng(42)
        p = rng.dirichlet([2., 1., .5], size=40)
        ref = np.array([[40, 3, 1, 4], [2, 19, 3, 7], [3, 7, 50, 4]])
        x = rng.poisson(3 * (p @ ref))
        start = .7 * p + .3 * p.mean(0)
        z, info = refine_prevalence(start, ref, sparse.csr_matrix(x))
        self.assertTrue(np.isfinite(z).all() and np.all(z >= 0))
        self.assertIn(info["reallocation_steps"], [0, 5, 10, 20, 40])
        np.testing.assert_allclose(z.sum(1), 1., rtol=0., atol=1.e-9)
        np.testing.assert_allclose(z.mean(0), start.mean(0), rtol=0., atol=1.e-7)
        v, _ = refine_prevalence(start[::-1], ref, x[::-1])
        np.testing.assert_allclose(z, v[::-1], atol=1.e-9)

    def test_uninformative_keeps_input(self):
        p = np.array([[.4, .6], [.1, .9]])
        q, info = refine_prevalence(p, np.ones((2, 5)), np.ones((2, 5)))
        np.testing.assert_allclose(q, p)
        self.assertEqual(info["reallocation_steps"], 0)
