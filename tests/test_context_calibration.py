import unittest

import numpy as np
from scipy import sparse

from spaanno.enhancement import adaptive, dual
from spaanno.enhancement.calibration import Estimate, Solver, mixing
from spaanno.enhancement.patches import ContextKernel


class ContextCalibrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(242815)
        self.x = rng.poisson(3., (30,13)).astype(float)
        self.y = rng.poisson(2., (30,6)).astype(float)
        self.xy = np.column_stack(np.unravel_index(np.arange(30), (6,5))).astype(float)
        self.R = rng.poisson(2., (21,13)).astype(float)
        self.target = rng.poisson(2., (21,6)).astype(float)
        self.m = dual.fit(self.x, self.R, self.xy)
        self.plan = adaptive.Recovery(self.x, self.xy, self.m)
        self.arms = {k: self.m.scores(k)@self.target for k in ('learned','expression','self')}
        self.i, self.j = np.arange(24), np.arange(24,30)

    def test_inner_calibration(self):
        x = self.x[:, :5]
        y = self.y[self.i]
        gram = x @ x.T
        coef = Solver(x, .7, self.i, self.j, False)
        direct = Solver(gram, .7, self.i, self.j, True)
        for a, b in zip(coef.apply(y), direct.apply(y), strict=True):
            np.testing.assert_allclose(a, b, atol=1.e-11, rtol=0.)
        n = len(y)
        adjacency = sparse.csr_matrix(np.roll(np.eye(n), 1, axis=1))
        kernel = coef.pair_operator(adjacency)
        np.testing.assert_allclose(kernel.toarray(), direct.pair_operator(adjacency).toarray(),
                                   atol=1.e-11, rtol=0.)
        # Hold the penalty and design fixed, then delete both endpoints by hand.
        penalty = .7*np.sum((x[self.i] - x[self.i].mean(0))**2)/n
        vals = kernel@coef.apply(y)[1]
        for i in range(n):
            j = (i+1)%n
            keep = np.setdiff1d(self.i,[i,j])
            means = x[keep].mean(0)
            q = x[keep]-means
            slopes = np.linalg.solve(q.T@q + penalty*np.eye(q.shape[1]), q.T@y[keep])
            direct_remainder = y[j]-y[keep].mean(0)-(x[j]-means)@slopes
            np.testing.assert_allclose(vals[i], direct_remainder, atol=1.e-10, rtol=0.)

    def test_gate_responds_to_visible_skill(self):
        y = np.ones((16,3))
        a, b = Estimate(y, y), Estimate(y, y*.1)
        self.assertEqual(mixing(y, a, b), 1.)
        self.assertEqual(mixing(y, b, a), 0.)
        self.assertEqual(mixing(y, b, b), 0.)

    def test_hidden_and_buffer_invariance(self):
        self.i = np.arange(17)
        a = self.plan.predict(self.i, self.j, self.y[self.i], self.arms)
        self.y[17:] = 1.e8
        b = self.plan.predict(self.i, self.j, self.y[self.i], self.arms)
        np.testing.assert_array_equal(a.prediction, b.prediction)
        self.assertTrue(0. <= a.summary["dual_fraction"] <= 1.)
        self.assertTrue(np.isfinite(a.prediction).all() and (a.prediction >= 0.).all())

    def test_empty_small_and_zero(self):
        for count in (0, 1, 2):
            it = self.i[:count]
            out = self.plan.predict(it,self.j,self.y[it],self.arms)
            self.assertTrue((out.prediction >= 0).all())
            if count == 0:
                np.testing.assert_array_equal(out.prediction, self.arms['learned'][self.j])
        p = {k: np.zeros_like(a) for k, a in self.arms.items()}
        out = self.plan.predict(self.i, self.j, 0.*self.y[self.i], p)
        np.testing.assert_array_equal(out.prediction, 0.)

    def test_invalid_axes(self):
        with self.assertRaises(ValueError):
            self.plan.predict(self.i, self.i, self.y[self.i], self.arms)
        with self.assertRaises(ValueError):
            self.plan.predict(self.i, self.j, self.y[self.i], {'learned':self.arms['learned']})
        with self.assertRaises(ValueError):
            self.plan.predict(self.i, self.j, -1.-self.y[self.i], self.arms)

    def test_rotations_and_scale(self):
        pos = 13.*self.xy[:, ::-1]+11.
        m = dual.fit(self.x, self.R, pos)
        plan = adaptive.Recovery(self.x, pos, m)
        p = {k:m.scores(k)@self.target for k in self.arms}
        a = self.plan.predict(self.i, self.j, self.y[self.i], self.arms)
        b = plan.predict(self.i, self.j, self.y[self.i], p)
        np.testing.assert_allclose(a.prediction,b.prediction, atol=1.e-8, rtol=0.)

    def test_fit_gene_landmarks(self):
        # Force the landmark pathway with all locations as landmarks.
        for gap in (.05,.22,.45):
            self.m.gap = gap
            trend = adaptive.Trend(self.x,self.xy,self.m)
            u = ContextKernel(self.x,self.m,trend,"learned",maximum=30,exact_limit=10)
            v = ContextKernel(self.x,self.m,trend,"learned")
            self.assertFalse(u.small)
            np.testing.assert_allclose(u.extended@u.extended.T, v.extended,
                                       atol=5.e-7,rtol=0.)
        # Also exercise the bounded feature branch over the production threshold.
        xy = np.column_stack(np.unravel_index(np.arange(1560), (39,40))).astype(float)
        x = np.tile(self.x,(52,1))
        m = dual.fit(x,self.R,xy)
        plan = adaptive.Recovery(x,xy,m)
        self.assertFalse(plan.physical.kernel.small)
        p = {k:m.scores(k)@self.target for k in self.arms}
        a = plan.predict(np.arange(60),np.arange(60,1560),self.y.repeat(2,axis=0),p)
        self.assertTrue(np.isfinite(a.prediction).all() and (a.prediction>=0.).all())


if __name__ == '__main__':
    unittest.main()
