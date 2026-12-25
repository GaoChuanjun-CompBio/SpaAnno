"""Tests for fit-depth offsets, bounded local calibration and fallback."""
import unittest

import numpy as np

from spaanno.enhancement import adaptive, dual
from spaanno.enhancement.calibration import Estimate
from spaanno.enhancement.conditional import Context


class ConditionalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(437)
        self.x = x = rng.poisson(np.linspace(1, 8, 36)[:,None], (36, 12)).astype(float)
        self.y = rng.poisson(3., (36,6)).astype(float)
        self.xy = xy = np.column_stack(np.unravel_index(np.arange(36), (6,6))).astype(float)
        ref = rng.poisson(.2, (20,12)).astype(float)
        ref[:,0] += 10.
        model = dual.fit(x,ref,xy)
        self.c = Context(x,model)
        self.plan = adaptive.Recovery(x,xy,model)
        self.assertTrue(self.c.mismatch > 0.)
        # Interleave both ranges so the hidden points cover low and high depth.
        self.i = np.flatnonzero(np.arange(36) % 3 != 0)
        self.j = np.arange(0,36,3)
        self.data = adaptive.observed(self.plan.physical.plan,self.i,self.j,self.y[self.i])
        r = rng.poisson(.8,(20,6)).astype(float)
        self.p = {k:model.scores(k)@r for k in ('learned','self')}

    def test_centering(self):
        self.assertAlmostEqual(float(self.c.spatial.mean()),0.)
        self.assertAlmostEqual(float(self.c.expression.mean()),0.)
        self.assertGreater(float(np.abs(self.c.spatial-self.c.expression).max()),0.)

    def test_weight_calibration(self):
        y = self.data.y
        t = self.y[self.j]
        bad,good = Estimate(t+4, y), Estimate(t, y*0.)
        a,s = self.c.combine(self.data,bad,good)
        np.testing.assert_allclose(s,1.,atol=1.e-10)
        np.testing.assert_allclose(a,t)
        b,r = self.c.combine(self.data,good,bad)
        np.testing.assert_allclose(b,t)
        np.testing.assert_allclose(r,0.)
        _,r = self.c.combine(self.data,bad,bad)
        np.testing.assert_array_equal(r,0.)

    def test_local_and_block_invariance(self):
        y = self.data.y
        t = self.y[self.j]
        u = np.arange(len(y))[:,None]/len(y)
        a,b = Estimate(t+1,y*u), Estimate(t-1,y*(1-u))
        v,w = self.c.combine(self.data,a,b,block=1)
        x,z = self.c.combine(self.data,a,b,block=7)
        np.testing.assert_allclose(w,z,atol=1.e-10)
        np.testing.assert_allclose(v,x,atol=1.e-10)
        self.assertTrue((z>=0.).all() and (z<=1.).all())
        self.assertGreater(float(np.ptp(z)),0.)
        with self.assertRaises(ValueError):
            self.c.combine(self.data,a,b,block=0)

    def test_no_gain_aligned(self):
        self.c.mismatch=0.
        q,r = self.p['learned'], self.p['self']
        for arm in [self.plan.anchor,self.plan.physical]:
            a=self.c.estimate(arm,self.data,q,r,self.c.spatial)
            b=arm.estimate(self.data,q,r)[0]
            np.testing.assert_array_equal(a.predicted,b.predicted)
            np.testing.assert_array_equal(a.residual,b.residual)

    def test_fold_permutation(self):
        y=self.data.y
        a=self.plan.predict(self.i,self.j,y,self.p)
        b=self.plan.predict(self.i[::-1],self.j[::-1],y[::-1],self.p)
        np.testing.assert_allclose(a.prediction,b.prediction[::-1],atol=1.e-9,rtol=0)
        np.testing.assert_allclose(a.comparison['dual_fraction_by_spot'],
                                   b.comparison['dual_fraction_by_spot'][::-1],atol=1.e-9,rtol=0)
        self.assertTrue(0. <= a.summary['min_dual_fraction'] <= a.summary['max_dual_fraction'] <= 1.)

    def test_sparse_response(self):
        y=self.data.y.copy()
        y[:,:3]=0.
        p={k:v.copy() for k,v in self.p.items()}
        for v in p.values():
            v[:,:3]=0.
        got=self.plan.predict(self.i,self.j,y,p)
        np.testing.assert_allclose(got.prediction[:,:3],0.,atol=1.e-12)
        self.assertTrue(np.isfinite(got.prediction).all())
