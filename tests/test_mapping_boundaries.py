"""Mechanism checks for the boundary-aware projection and calibrated recovery."""
from dataclasses import replace
import unittest

import numpy as np
from spaanno.enhancement import dual, adaptive


class BoundaryMapping(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2108)
        xy = np.column_stack(np.unravel_index(np.arange(64), (8, 8))).astype(float)
        r = rng.poisson(1., (20, 16)).astype(float)
        x = rng.poisson(2., (64, 16)).astype(float)
        x[:32, :8] += 18.
        x[32:, 8:] += 18.
        self.x, self.r, self.xy = x, r, xy
        self.model = dual.fit(x, r, xy)
        self.yref = rng.poisson(1., (20, 8)).astype(float)

    def test_geometry_is_not_an_exposure_input(self):
        m = self.model
        p = dual.fit(self.x, self.r, self.xy[np.random.default_rng(22).permutation(len(self.x))])
        self.assertGreater(np.max(np.abs(m.components[1]-p.components[1])), 1.e-6)
        np.testing.assert_allclose(m.scores('expression'), p.scores('expression'), atol=1.e-10)
        np.testing.assert_array_equal(m.exposure(), p.exposure())
        np.testing.assert_array_equal(m.exposure('spatial'), m.exposure('expression'))
        self.assertAlmostEqual(p.amplitude, m.amplitude)

    def test_boundary_and_normalization(self):
        m = self.model
        original = m.spatial_graph[:32, 32:].sum()
        revised = m.boundary_graph[:32, 32:].sum()
        self.assertGreater(original, 0.)
        self.assertLess(revised, original)
        np.testing.assert_allclose(m.boundary_graph.sum(1).A1, 1.)
        self.assertTrue(np.all((m.alpha >= 0.) & (m.alpha <= 1.)))
        self.assertTrue(np.any(m.alpha == 0.))
        np.testing.assert_allclose(m.scores()[m.alpha == 0.], m.scores('expression')[m.alpha == 0.])

    def test_isolated_sites_do_not_borrow(self):
        one = dual.fit(self.x[:1], self.r, self.xy[:1])
        self.assertEqual(float(one.alpha[0]), 0.)
        np.testing.assert_allclose(one.scores(), one.scores('expression'))
        self.assertTrue(np.isfinite(one.scores()).all())

    def test_small_panels_do_not_fit_unidentified_slope(self):
        a = dual.fit(self.x[:, :7], self.r[:, :7], self.xy)
        np.testing.assert_array_equal(a.alpha, np.zeros(len(self.x)))

    def test_projection_gate_does_not_change_recovery_context(self):
        m = self.model
        control = replace(m, alpha=np.zeros_like(m.alpha))
        np.testing.assert_allclose(m.context_weight(), control.context_weight())
        a = adaptive.Recovery(self.x, self.xy, m)
        b = adaptive.Recovery(self.x, self.xy, control)
        np.testing.assert_allclose(a.physical.adjusted, b.physical.adjusted)
        np.testing.assert_allclose(a.anchor.adjusted, b.anchor.adjusted)

    def test_zero_profiles_are_finite(self):
        x = self.x.copy()
        x[:4] = 0.
        m = dual.fit(x, self.r, self.xy)
        p = {a: m.scores(a)@self.yref for a in ('learned', 'self')}
        rec = adaptive.Recovery(x, self.xy, m)
        out = rec.predict(np.arange(16, 64), np.arange(0, 8), np.zeros((48, 8)), p)
        self.assertTrue(np.isfinite(out.prediction).all())
        self.assertTrue(np.all(out.prediction >= 0.))
        np.testing.assert_array_equal(rec.predict([], np.arange(4), np.zeros((0, 8)), p).prediction,
                                      p['learned'][:4])


if __name__ == '__main__':
    unittest.main()
